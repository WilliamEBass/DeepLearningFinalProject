from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharLSTM(nn.Module):
    """Stacked LSTM language model; the hidden state starts at zero for every input window."""

    def __init__(self, vocab_size: int, block_size: int = 256, n_embd: int = 384, n_hidden: int = 880,
                 n_layer: int = 2, dropout: float = 0.2):
        super().__init__()
        self.context_length = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(n_embd, n_hidden, num_layers=n_layer, batch_first=True,
                            dropout=dropout if n_layer > 1 else 0.0)
        self.lm_head = nn.Linear(n_hidden, vocab_size)

    def forward(self, idx: torch.Tensor,
                targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.context_length:
            raise ValueError(f"Sequence length {T} exceeds the model's context length {self.context_length}")

        # (B, T) ids -> (B, T, n_embd). No position input: order comes from reading left to right
        x = self.drop(self.tok_emb(idx))

        # (B, T, n_embd) -> (B, T, n_hidden). No initial state is passed, so every window starts from
        # zeros and the LSTM sees exactly the same 256 characters the GPT does. Kept in float32 because
        # cuDNN's LSTM kernels are not reliable under bf16 autocast.
        with torch.autocast(device_type=idx.device.type, enabled=False):
            h, _ = self.lstm(x.float())

        # (B, T, n_hidden) -> (B, T, vocab): scores for the next character at every position
        logits = self.lm_head(self.drop(h))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
