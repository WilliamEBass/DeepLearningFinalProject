from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

POS_ENCODINGS = ("learned", "sinusoidal", "none")


def sinusoidal_table(n_positions: int, dim: int) -> torch.Tensor:
    """Return the fixed (n_positions, dim) sine/cosine position table from Vaswani et al. (2017)."""
    pos = torch.arange(n_positions).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    table = torch.zeros(n_positions, dim)
    table[:, 0::2] = torch.sin(pos * freq)
    table[:, 1::2] = torch.cos(pos * freq)
    return table


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention where each position sees only itself and earlier positions."""

    def __init__(self, n_embd: int, n_head: int, dropout: float, bias: bool):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        self.n_head = n_head
        self.dropout = dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.resid_drop = nn.Dropout(dropout)
        self.store_attention = False
        self.attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        # (B, T, C) -> q, k, v each (B, n_head, T, head_dim): every head attends independently
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))

        if self.store_attention:
            # Explicit path that keeps the (B, n_head, T, T) weights for plotting; used in eval only
            scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(k.size(-1))
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
            self.attention = weights.detach()
            y = weights.to(v.dtype) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.dropout if self.training else 0.0)

        # (B, n_head, T, head_dim) -> (B, T, C): concatenate the heads, then mix them
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class FeedForward(nn.Module):
    def __init__(self, n_embd: int, dropout: float, bias: bool):
        super().__init__()
        self.fc = nn.Linear(n_embd, 4 * n_embd, bias=bias)
        self.proj = nn.Linear(4 * n_embd, n_embd, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LayerNorm decoder block: attention then feed-forward, each inside a residual connection."""

    def __init__(self, n_embd: int, n_head: int, dropout: float, bias: bool):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd, bias=bias)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout, bias)
        self.ln2 = nn.LayerNorm(n_embd, bias=bias)
        self.mlp = FeedForward(n_embd, dropout, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Decoder-only Transformer that predicts the next character at every position."""

    def __init__(self, vocab_size: int, block_size: int = 256, n_layer: int = 6, n_head: int = 6,
                 n_embd: int = 384, dropout: float = 0.2, bias: bool = True, pos_encoding: str = "learned"):
        super().__init__()
        if pos_encoding not in POS_ENCODINGS:
            raise ValueError(f"pos_encoding must be one of {POS_ENCODINGS}, got {pos_encoding!r}")
        self.context_length = block_size
        self.pos_encoding = pos_encoding

        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        if pos_encoding == "learned":
            self.pos_emb = nn.Embedding(block_size, n_embd)
        elif pos_encoding == "sinusoidal":
            self.register_buffer("pos_table", sinusoidal_table(block_size, n_embd), persistent=False)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(n_embd, n_head, dropout, bias) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd, bias=bias)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor,
                targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.context_length:
            raise ValueError(f"Sequence length {T} exceeds the model's context length {self.context_length}")

        # (B, T) character ids -> (B, T, C) vectors carrying both identity and position
        x = self.tok_emb(idx)
        if self.pos_encoding == "learned":
            x = x + self.pos_emb(torch.arange(T, device=idx.device))
        elif self.pos_encoding == "sinusoidal":
            x = x + self.pos_table[:T]
        x = self.drop(x)

        # Each block keeps the shape (B, T, C); attention mixes in information from earlier positions
        for block in self.blocks:
            x = block(x)

        # (B, T, C) -> (B, T, vocab): scores for the next character at every position
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def attention_maps(self, idx: torch.Tensor) -> torch.Tensor:
        """Return attention weights of shape (n_layer, B, n_head, T, T) for input idx."""
        was_training = self.training
        self.eval()
        for block in self.blocks:
            block.attn.store_attention = True
        try:
            self(idx)
            return torch.stack([block.attn.attention for block in self.blocks])
        finally:
            for block in self.blocks:
                block.attn.store_attention = False
                block.attn.attention = None
            self.train(was_training)
