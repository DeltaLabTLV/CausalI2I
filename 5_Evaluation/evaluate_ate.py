"""Call evaluate(model, data, pairs) with data from prepare_evaluation_data."""
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

# Indices into the shared vector of per-window contributions.
BLOCKS = {"OM":[0], "DR":[1], "IPW":[2], "HAJEK":[3,4,5,6],
          "ABLT":[7,8,9,10], "DR_HAJEK":[0,11,4,12,6],
          "PLR":[13,15], "PLR2":[13,14,15,16,17,18]}

def evaluate(
    model, data, pairs, clip=1e-6,
    user_normalized=True,
    window_batch_size=256, cause_batch_size=16,
    penalty=20.0,
):
    """Return pair-level ATEs and standard errors for every estimator in BLOCKS.

    Pass the dictionary returned by prepare_evaluation_data. With user_normalized
    enabled, each user contributes one mean vector to the sandwich variance.
    """
    model.eval()
    device = model.device
    pairs = np.asarray(pairs, dtype=np.int64)
    N, P = len(data["seq"]), len(pairs)

    # Pair indexing
    causes, cause_idx = np.unique(pairs[:, 0], return_inverse=True)
    outcomes, outcome_idx = np.unique(pairs[:, 1], return_inverse=True)
    A_to_idx = data["A_to_unique_A_idx"]

    # User normalization
    if user_normalized:
        user = data["window_user"]
        _, first_idx, user_idx, counts = np.unique(
            user, return_index=True, return_inverse=True,
            return_counts=True,
        )
        order = np.argsort(first_idx)
        user_idx = np.argsort(order)[user_idx]
        counts = counts[order]
        U = len(counts)

        assert U >= 2
        assert np.all(user_idx[1:] >= user_idx[:-1]), \
            "Windows must be grouped by user"

    assert N >= 2
    assert data["seq"].shape[1] == model.max_seq_len - 1

    # Precompute pair indices for each cause batch
    cause_groups = []
    for a in range(0, len(causes), cause_batch_size):
        ids = np.arange(a, min(a + cause_batch_size, len(causes)))
        pair_ids = np.flatnonzero(
            (cause_idx >= ids[0]) & (cause_idx <= ids[-1])
        )
        cause_groups.append((pair_ids, torch.as_tensor(causes[ids], device=device),
            torch.as_tensor(cause_idx[pair_ids] - ids[0], device=device),
            torch.as_tensor(outcome_idx[pair_ids], device=device),
            [A_to_idx[int(i)] for i in causes[ids]]))

    # Model embeddings for requested outcomes
    J = torch.as_tensor(outcomes, device=device)

    n = U if user_normalized else N
    sums = np.zeros((P, 19))
    cross = {key: np.zeros((P,len(cols),len(cols))) for key,cols in BLOCKS.items()}
    pending = np.zeros_like(sums)

    def accumulate(rows, ids):
        sums[ids] += rows.sum(axis=0)
        for key, cols in BLOCKS.items():
            v = rows[:, :, cols]
            cross[key][ids] += np.einsum("bpi,bpj->pij", v, v)

    with torch.inference_mode():
        E = model.item_embedding(J)
        W = model.month_decoder.weight[J]
        b = model.month_decoder.bias[J]

        for start in tqdm(
                range(0, N, window_batch_size), 
                desc=f"Device - {device}", 
                smoothing=0.1
            ):
            sl = slice(start, min(start + window_batch_size, N))
            B = len(data["seq"][sl])

            H = torch.as_tensor(data["seq"][sl], device=device)
            M = torch.as_tensor(data["month_id"][sl], device=device)
            T = torch.as_tensor(data["treatment_items"][sl], device=device)
            F = torch.as_tensor(data["future_items"][sl], device=device)

            cache = model.build_kv_cache(H)

            # Shared untreated predictions and observed outcomes
            month_logits = model.month_embedding(M) @ W.T + b
            l0 = cache["h0"] @ E.T + month_logits
            seen = (H[:, :, None] == J).any(dim=1)
            m0 = torch.sigmoid(l0 - penalty * seen)
            Y = (F[:, :, None] == J).any(dim=1).float()

            for pair_ids, I, local_c, local_j, pi_cols in cause_groups:
                h1 = model.append_items_from_cache(
                    cache, I.expand(B, -1)
                )

                # Treated predictions for the requested pairs
                l1 = h1 @ E.T + month_logits[:, None, :]
                m1 = torch.sigmoid(
                    l1[:, local_c, local_j]
                    - penalty * (
                        seen[:, local_j] |
                        (I[local_c] == J[local_j])
                    )
                )

                p0 = m0[:, local_j]
                y = Y[:, local_j]
                t = (T[:, None] == I).float()[:, local_c]

                pi = torch.sigmoid(torch.as_tensor(
                    data["calibrated_logits_matrix"][sl][:, pi_cols],
                    device=device, dtype=torch.float32
                )).clamp(
                    max(clip, 1e-6), 1 - max(clip, 1e-6)
                )[:, local_c]

                w1 = t / pi
                w0 = (1-t) / (1-pi)
                d = m1-p0
                u, v = w1*(y-m1), w0*(y-p0)
                z1, z0 = w1*y, w0*y
                r = t-pi
                a, b0 = r*(y-p0), r.square()
                rows = torch.stack((d,d+u-v,z1-z0,z1,w1,z0,w0,t*y,t,
                                    (1-t)*y,1-t,u,v,a,pi*a,b0,pi*b0,
                                    pi.square()*b0,pi),dim=-1).cpu().numpy().astype(np.float64)
                if user_normalized:
                    users = user_idx[sl]
                    first = np.r_[0, np.flatnonzero(np.diff(users))+1]
                    rows = np.add.reduceat(rows, first, axis=0) / counts[users[first],None,None]
                    rows[0] += pending[pair_ids]
                    pending[pair_ids] = 0
                    if sl.stop < N and user_idx[sl.stop] == users[-1]:
                        pending[pair_ids] = rows[-1]
                        rows = rows[:-1]
                accumulate(rows, pair_ids)

    result = pd.DataFrame({"cause_id":pairs[:,0], "effect_id":pairs[:,1]})
    for key, cols in BLOCKS.items():
        x = sums[:,cols] / n
        g = np.ones_like(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            if key in ("HAJEK", "ABLT", "DR_HAJEK"):
                j = int(key == "DR_HAJEK")
                a, b, c, f = x[:, j:].T

                treated = np.divide(a, b, out=np.zeros_like(a), where=b != 0)
                control = np.divide(c, f, out=np.zeros_like(c), where=f != 0)
                value = treated - control + (x[:, 0] if j else 0)

                # Give an empty arm zero contribution to the standard error.
                inv_treated = np.divide(1, b, out=np.zeros_like(b), where=b != 0)
                inv_control = np.divide(1, f, out=np.zeros_like(f), where=f != 0)
                g[:, j:] = np.stack(
                    (
                        inv_treated,
                        -treated * inv_treated,
                        -inv_control,
                        control * inv_control,
                    ),
                    axis=1,
                )
            elif key == "PLR":
                a,b = x.T
                value = a/b
                g = np.stack((1/b,-value/b),axis=1)
            elif key == "PLR2":
                a,h,b,c,f,e = x.T
                det = b*f-c*c
                valid = (b>0)&(f>0)&(det>1e-10*b*f)
                intercept, slope = (f*a-c*h)/det,(b*h-c*a)/det
                value = intercept+e*slope
                s,t = (f-c*e)/det,(b*e-c)/det
                g = np.stack((s,t,-s*intercept,-s*slope-t*intercept,-t*slope,slope),axis=1)
            else:
                value = x[:,0]
            cov = cross[key] - n*x[:,:,None]*x[:,None,:]
            var = np.einsum("pi,pij,pj->p",g,cov,g)
            se = np.sqrt(np.maximum(var,0)/(n*(n-1)))
        if key == "PLR2":
            value = np.where(valid,value,result["PLR"])
            se = np.where(valid,se,result["STD_PLR"])
        result[key] = value
        result["STD_"+key] = se
    
    # Kish effective sample size per arm: (Σw)² / Σw², with w1=t/π and w0=(1-t)/(1-π)
    S = cross["HAJEK"]   # Σ v vᵀ, v = (z1, w1, z0, w0)
    num_t, den_t = sums[:, 4]**2, S[:, 1, 1]
    num_c, den_c = sums[:, 6]**2, S[:, 3, 3]
    num_p, den_p = (sums[:, 4] + sums[:, 6])**2, S[:, 1, 1] + S[:, 3, 3] + 2 * S[:, 1, 3]
    result["ESS_treated"] = np.divide(num_t, den_t, out=np.zeros_like(num_t), where=den_t > 0)
    result["ESS_control"] = np.divide(num_c, den_c, out=np.zeros_like(num_c), where=den_c > 0)
    result["ESS_pooled"]  = np.divide(num_p, den_p, out=np.zeros_like(num_p), where=den_p > 0)

    return result

