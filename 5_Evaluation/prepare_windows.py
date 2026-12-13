# prepare_windows.py

import numpy as np
import pandas as pd
import torch
import pickle
from tqdm.auto import tqdm

from pathlib import Path
import sys
base_path = Path.cwd().parents[0]
sys.path.insert(0, str(base_path / '2_Propensities'))
import SASRec_class as sasrec


def prepare_evaluation_data(
    DATASET,
    base_artifacts,
    k=10,
    batch_size=4096,
    data_csv=None,
    chosen_pairs_path=None,
):

    # 1. Load data and model artifacts
    if data_csv is None:
        data_csv = (
            base_artifacts / "Datasets" / "Processed" / DATASET / "data_clean.csv"
        )
    else:
        data_csv = Path(data_csv)

    if chosen_pairs_path is None:
        chosen_pairs_path = (
            base_artifacts / "Chosen_Pairs" / DATASET / "chosen_pairs_ids.pkl"
        )

    data_path = data_csv.parent
    data = pd.read_csv(data_csv)
    data = data.sort_values(
        ["user_id", "timestamp"],
        kind="stable"
    ).reset_index(drop=True)

    with open(data_path / 'test_users.pkl', 'rb') as f:
        test_users = pickle.load(f)

    model_path = base_artifacts / 'SASRec_Models' / DATASET

    with open(model_path / f'init_dict.pkl', 'rb') as f:
        init_dict_loaded = pickle.load(f)
    sasrec_model = sasrec.SASRecTorch(**init_dict_loaded)
    sasrec_model.load(model_path / f'sasrec.pt')
    L = init_dict_loaded['max_seq_len']

    with open(model_path / 'calibrator_params.pkl', 'rb') as f:
        calibrator_params = pickle.load(f)

    beta = calibrator_params['beta']

    with open(chosen_pairs_path, "rb") as f:
        chosen_pairs_ids = pickle.load(f)

    month_ser = pd.to_datetime(data['timestamp']).dt.strftime('%Y-%m')
    unique_months = sorted(month_ser.unique())
    month2id = {month: i for i, month in enumerate(unique_months)}
    data['month_id'] = month_ser.map(month2id)

    users_item_dict = (
        data.groupby('user_id')['item_id']
        .apply(list)
        .to_dict()
    )

    users_month_dict = (
        data.groupby('user_id')['month_id']
        .apply(list)
        .to_dict()
    )

    # 2. Prepare evaluation windows
    padding_idx = data['item_id'].max() + 1

    windows = []
    window_user = []
    month_ids = []

    for user_id in tqdm(
        test_users,
        desc="Preparing evaluation windows",
    ):
        user_sequence = users_item_dict[user_id]
        user_months = users_month_dict[user_id]

        padded_sequence = (
            [padding_idx] * (L - 1)
            + user_sequence
            + [padding_idx] * (k - 1)
        )

        for i in range(len(padded_sequence) - (L + k)):

            windows.append(
                padded_sequence[i:i + L + k + 1]
            )

            window_user.append(user_id)

            # windows[:, L] is the treatment/current item.
            # Because of the L-1 left-padding, its original
            # user-sequence index is i + 1.
            month_ids.append(
                user_months[i + 1]
            )

    windows = np.asarray(windows)
    window_user = np.asarray(window_user)
    month_ids = np.asarray(month_ids)

    seq = windows[:, :L]
    treatment_items = windows[:, L]
    future_items = windows[:, L + 1:]

    # 3. Calibrate propensities
    As = np.array([pair[0] for pair in chosen_pairs_ids])
    unique_As = np.unique(As)

    A_to_unique_A_idx = {
        A: i for i, A in enumerate(unique_As)
    }

    H_tensor = torch.as_tensor(
        windows[:, :L],
        dtype=torch.long,
    )

    A_tensor = torch.as_tensor(
        unique_As,
        dtype=torch.long,
        device=sasrec_model.device,
    )

    sasrec_model.eval()
    calibrated_logits_matrix = np.empty((len(seq), len(unique_As)), dtype=np.float16)

    with torch.no_grad():
        A_emb = sasrec_model.item_embedding(A_tensor)

        for start in tqdm(range(0, len(H_tensor), batch_size), desc="Processing propensities"):
            end = min(start + batch_size, len(H_tensor))

            H_batch = H_tensor[start:end].to(sasrec_model.device)

            month_batch = torch.as_tensor(
                month_ids[start:end],
                dtype=torch.long,
                device=sasrec_model.device,
            )

            h = sasrec_model.forward(H_batch)

            last_state = (
                h[:, -1, :]
                + sasrec_model.month_embedding(month_batch)
            )

            raw_logits = last_state @ A_emb.T
            log_sigmoid = torch.nn.functional.logsigmoid

            calibrated_logits = (
                beta[0]
                + beta[1] * log_sigmoid(raw_logits)
                + beta[2] * log_sigmoid(-raw_logits)
            )

            calibrated_logits_matrix[start:end] = calibrated_logits.cpu().numpy()

    return {
        'A_to_unique_A_idx': A_to_unique_A_idx,
        'seq': seq,
        'month_id': month_ids,
        'treatment_items': treatment_items,
        'future_items': future_items,
        'calibrated_logits_matrix': calibrated_logits_matrix,
        'window_user': window_user,
    }
