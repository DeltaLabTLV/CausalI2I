"""One-layer causal outcome model with an exact KV-cached inference path."""

import numpy as np
import pandas as pd
import math
import time
from datetime import datetime
from tqdm.auto import tqdm

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


# =============================================================================
# 1. CAUSAL TRANSFORMER BLOCK (one layer, one attention head)
# =============================================================================
class CausalBlock(nn.Module):
    """One pre-norm attention head followed by a feed-forward network."""

    def __init__(self, d_model, dropout):
        super().__init__()
        # Attention projections and normalization
        self.scale = 1 / math.sqrt(d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # Feed-forward network applied after attention
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

    def finish_attention_block(self, x, attention):
        """Apply attention output projection, residuals, and the feed-forward network."""
        # Standard pre-norm block: attention residual, then FFN residual
        x = x + self.dropout(self.out_proj(attention))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x

    def attention_last_tokens(self, x, valid, n_last):
        """Compute final states for the last n_last tokens, plus all keys and values."""
        # Keys and values are needed for every position; queries only for the last ones.
        z = self.norm1(x)
        k, v = self.k_proj(z), self.v_proj(z)
        q = self.q_proj(z[:, -n_last:])

        length = x.size(1)
        query_pos = torch.arange(length - n_last, length, device=x.device)
        key_pos = torch.arange(length, device=x.device)
        # Causal and padding masks: each query sees only valid earlier tokens (and itself).
        allowed = (key_pos <= query_pos[:, None])[None] & valid[:, None, :]

        scores = (q @ k.transpose(1, 2)) * self.scale
        weights = self.dropout(scores.masked_fill(~allowed, -torch.inf).softmax(-1))
        h = self.finish_attention_block(x[:, -n_last:], weights @ v)
        return h, k, v

    def attention_candidates(self, x_new, cache):
        """Compute each candidate token’s final state using shared history K/V."""
        # Each candidate is an alternative final token, not part of one longer sequence.
        z = self.norm1(x_new)
        q, k, v = self.q_proj(z), self.k_proj(z), self.v_proj(z)

        # Scores against cached history, plus each candidate's own self-attention score.
        history_scores = (q @ cache['K'].transpose(1, 2)) * self.scale
        self_scores = (q * k).sum(-1, keepdim=True) * self.scale
        scores = torch.cat([history_scores, self_scores], dim=-1)
        scores[:, :, :-1] = scores[:, :, :-1].masked_fill(
            ~cache['valid'][:, None, :], -torch.inf
        )

        weights = self.dropout(scores.softmax(-1))
        # Combine the cached history values and each candidate's own value.
        attention = (
            weights[:, :, :-1] @ cache['V']
            + weights[:, :, -1:] * v
        )
        return self.finish_attention_block(x_new, attention)


# =============================================================================
# 2. OUTCOME MODEL: embeddings, predictions, training, and inference
# =============================================================================
class OutcomeModel(nn.Module):
    """
    Predict which items occur in the 10-item future window.

    Input:  seq = [x_1, ..., x_L, i]             (B, L+1)
    Output: logits for the SAME future window from:
        h0: [x_1, ..., x_L]                      (B, num_items)
        h1: [x_1, ..., x_L, i]                   (B, num_items)

    No treatment indicator is needed. Item i is the actual last sequence item.
    """

    def __init__(
            self, 
            num_items, 
            num_months, 
            max_seq_len=51,
            d_model=128, 
            d_month=16,
            dropout=0.2, 
            device='cpu'):
        super().__init__()

        # Model dimensions and PAD index (PAD is not a predicted outcome)
        self.num_items = num_items
        self.num_months = num_months
        self.max_seq_len = max_seq_len  # Includes the appended item
        self.d_model = d_model
        self.d_month = d_month
        self.dropout = dropout
        self.device = torch.device(device)
        self.padding_idx = num_items

        # Item/position embeddings and a separate month effect on outcome logits
        self.item_embedding = nn.Embedding(num_items + 1, d_model, padding_idx=num_items)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.month_embedding = nn.Embedding(num_months, d_month)
        self.month_decoder = nn.Linear(d_month, num_items)
        self.block = CausalBlock(d_model, dropout)

        # Initialize item embeddings; keep the padding vector at zero.
        nn.init.normal_(self.item_embedding.weight, std=d_model ** -0.5)
        with torch.no_grad():
            self.item_embedding.weight[self.padding_idx].zero_()
        self.to(self.device)

    # -------------------------------------------------------------------------
    # Sequence representations and KV-cached candidate evaluation
    # -------------------------------------------------------------------------
    def embed(self, seq):
        # Absolute positions within the fixed-length window
        positions = torch.arange(seq.size(1), device=seq.device)
        return self.item_embedding(seq) + self.pos_embedding(positions)

    def history_states(self, seq):
        """Get the last two history states in one attention pass."""
        states, _, _ = self.block.attention_last_tokens(
            self.embed(seq), seq != self.padding_idx, n_last=2
        )
        return states  # (B, 2, d_model)

    def build_kv_cache(self, history):
        """Compute K/V once, plus the history-only representation h0."""
        # Reuse these K/V tensors for every candidate cause item on this history.
        h0, k, v = self.block.attention_last_tokens(
            self.embed(history), history != self.padding_idx, n_last=1
        )
        return {'K': k, 'V': v, 'valid': history != self.padding_idx,
                'h0': h0[:, 0], 'length': history.size(1)}

    def append_items_from_cache(self, cache, cause_items):
        """cause_items: (B, C); return independent final states (B, C, d_model)."""
        x = self.item_embedding(cause_items) + self.pos_embedding.weight[cache['length']]
        return self.block.attention_candidates(x, cache)

    # -------------------------------------------------------------------------
    # Outcome heads: all outcomes or only selected cause-outcome pairs
    # -------------------------------------------------------------------------
    def outcome_logits(self, states, month_id):
        """Score every outcome item; states has shape (B, C, d_model)."""
        # Tie outcome weights to input item embeddings; add month-specific logits.
        item_weights = self.item_embedding.weight[:self.num_items]
        month_shift = self.month_decoder(self.month_embedding(month_id))
        return states @ item_weights.T + month_shift[:, None, :]

    def pair_logits(self, states, month_id, outcome_items):
        """Score selected outcomes: states (B, C, d), outcome_items (C,)."""
        item_vec = self.item_embedding(outcome_items)
        month_vec = self.month_embedding(month_id)
        month_weights = self.month_decoder.weight[outcome_items]
        month_bias = self.month_decoder.bias[outcome_items]
        return (states * item_vec[None]).sum(-1) + month_vec @ month_weights.T + month_bias

    def forward(self, seq, month_id):
        """Return unmasked logits (B, 2, num_items), for h0 and h1."""
        return self.outcome_logits(self.history_states(seq), month_id)

    # -------------------------------------------------------------------------
    # Mask previously consumed items in each prediction
    # -------------------------------------------------------------------------
    def mask_logits(self, logits, seq, penalty=20.0):
        """Mask seen items separately for the L and L+1 predictions."""
        B = seq.size(0)
        mask = torch.zeros(B, 2, self.num_items + 1, dtype=torch.bool, device=seq.device)
        # h0 has seen L items; h1 has seen L+1 items.
        mask[:, 0].scatter_(1, seq[:, :-1], True)
        mask[:, 1].scatter_(1, seq, True)
        return logits - penalty * mask[:, :, :self.num_items]

    # -------------------------------------------------------------------------
    # Training: both history lengths predict the SAME ten-item future window
    # -------------------------------------------------------------------------
    def _make_loader(self, dataset, batch_size, shuffle):
        tensors = [torch.as_tensor(dataset[key], dtype=torch.long)
                   for key in ('seq', 'month_id', 'future_items')]
        return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)

    def _run_epoch(self, loader, optimizer, penalty, data_type):
        self.train(optimizer is not None)
        total = torch.zeros(2, device=self.device)
        count = 0

        n_batches = len(loader)

        with torch.set_grad_enabled(optimizer is not None):
            for batch_idx, (seq, month_id, future_items) in enumerate(loader):
                print(
                    f"{data_type} - Batch {batch_idx + 1}/{n_batches} ({batch_idx/n_batches:.1%}) ...", 
                    end="\r")
                
                seq = seq.to(self.device)
                month_id = month_id.to(self.device)
                future_items = future_items.to(self.device)

                # PAD has its own column, which we discard after marking the targets.
                target = torch.zeros(len(seq), self.num_items + 1, device=self.device)
                target.scatter_(1, future_items, 1.0)
                target = target[:, :self.num_items]

                # One attention pass supplies both prediction states.
                logits = self.mask_logits(self.forward(seq, month_id), seq, penalty)
                loss_by_position = F.binary_cross_entropy_with_logits(
                    logits, target[:, None, :].expand_as(logits), reduction='none'
                ).mean(dim=(0, 2))

                # Average the two losses; validation skips backward/optimizer steps.
                if optimizer is not None:
                    optimizer.zero_grad()
                    loss_by_position.mean().backward()
                    optimizer.step()

                total += loss_by_position.detach() * len(seq)
                count += len(seq)

        return (total / count).cpu().tolist()

    def fit(self, train_dataset, valid_dataset=None, batch_size=256,
            lr=1e-3, weight_decay=0.0, num_epochs=20, penalty=20.0):
        """Train both predictions against the same future_items window."""
        train_loader = self._make_loader(train_dataset, batch_size, shuffle=True)
        valid_loader = (self._make_loader(valid_dataset, batch_size, shuffle=False)
                        if valid_dataset is not None else None)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)

        self.batch_size, self.lr = batch_size, lr
        self.weight_decay, self.num_epochs = weight_decay, num_epochs
        start = time.perf_counter()
        print('Epoch | Train L   | Train L+1 | Valid L   | Valid L+1 | Elapsed')
        print('======|===========|===========|===========|===========|========')

        for epoch in range(1, num_epochs + 1):
            train0, train1 = self._run_epoch(train_loader, optimizer, penalty, data_type="Train")
            if valid_loader is not None:
                valid0, valid1 = self._run_epoch(valid_loader, None, penalty, data_type="Validation")
                valid_text = f'{valid0:.3e} | {valid1:.3e}'
            else:
                valid_text = '   -    |    -   '
            print(f'{epoch:5d} | {train0:.3e} | {train1:.3e} | '
                  f'{valid_text} | {time.perf_counter() - start:.1f}s')

    # -------------------------------------------------------------------------
    # Prediction and model persistence
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, seq, month_id, batch_size=256, penalty=20.0):
        """Return probabilities (N, 2, num_items) for both history lengths."""
        self.eval()
        dataset = TensorDataset(torch.as_tensor(seq, dtype=torch.long),
                                torch.as_tensor(month_id, dtype=torch.long))
        outputs = []
        for seq_b, month_b in DataLoader(dataset, batch_size=batch_size):
            seq_b, month_b = seq_b.to(self.device), month_b.to(self.device)
            logits = self.mask_logits(self.forward(seq_b, month_b), seq_b, penalty)
            outputs.append(torch.sigmoid(logits).cpu())
        return torch.cat(outputs).numpy()

    @torch.no_grad()
    def predict_pair(self, histories, month_ids, cause_item, outcome_item,
                     batch_size=1024, penalty=20.0):
        """
        Predict m0 and m1 for one cause-outcome pair over many L-item histories.

        Returns two 1D NumPy arrays, aligned with the input histories.
        """
        self.eval()
        dataset = TensorDataset(torch.as_tensor(histories, dtype=torch.long),
                                torch.as_tensor(month_ids, dtype=torch.long))
        m0, m1 = [], []

        for history, month in DataLoader(dataset, batch_size=batch_size):
            history, month = history.to(self.device), month.to(self.device)

            # Compute history once, then append the cause item
            cache = self.build_kv_cache(history)
            causes = torch.full((len(history), 1), cause_item,
                                dtype=torch.long, device=self.device)
            states = torch.stack((cache['h0'],
                                  self.append_items_from_cache(cache, causes)[:, 0]), dim=1)

            # Predict the requested outcome item
            outcome = torch.tensor([outcome_item], device=self.device)
            logits = self.pair_logits(states, month, outcome).squeeze(-1)

            # Apply the same masking rules as training
            seen = (history == outcome_item).any(dim=1)
            logits[:, 0] -= penalty * seen
            logits[:, 1] -= penalty * (seen | (cause_item == outcome_item))

            probs = logits.sigmoid().cpu().numpy()
            m0.append(probs[:, 0])
            m1.append(probs[:, 1])

        return np.concatenate(m0), np.concatenate(m1)

    # -------------------------------------------------------------------------
    # Save and load model functions
    # -------------------------------------------------------------------------

    def save(self, path, note=None):
        config = {key: getattr(self, key) for key in (
            'num_items', 'num_months', 'max_seq_len', 
            'd_model', 'd_month','dropout')}
        torch.save({'state_dict': self.state_dict(), 'config': config,
                    'note': note, 'saved_at': datetime.now().isoformat()}, path)

    def load(self, path, map_location='cpu'):
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        self.load_state_dict(checkpoint['state_dict'])
        self.to(self.device)
        print(f'Model loaded from {path}.')
        saved_time = datetime.fromisoformat(checkpoint["saved_at"])
        print(f'Model originally saved on {saved_time.strftime("%Y-%m-%d %H:%M:%S")}.')
        if "note" in checkpoint and checkpoint["note"] is not None:
            print(f'Note: {checkpoint["note"]}')
