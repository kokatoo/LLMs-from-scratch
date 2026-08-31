"""Multi-head causal attention, built from scratch."""
from __future__ import annotations

import torch
import torch.nn as nn

from llms_from_scratch.config import GPTConfig


class MultiHeadAttention(nn.Module):
    """Causal multi-head attention.

    One query/key/value projection each; the vectors are split across
    `num_heads`, scored with scaled dot-products, masked so a token can only
    attend to itself and earlier tokens, then merged and projected out.
    """

    # Type annotation for the registered buffer (mypy cannot infer it).
    mask: torch.Tensor

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        d_out = cfg.emb_dim
        self.d_out = d_out
        self.num_heads = cfg.n_heads
        self.head_dim = d_out // cfg.n_heads  # valid: emb_dim % n_heads == 0

        self.W_query = nn.Linear(d_out, d_out, bias=cfg.qkv_bias)
        self.W_key = nn.Linear(d_out, d_out, bias=cfg.qkv_bias)
        self.W_value = nn.Linear(d_out, d_out, bias=cfg.qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(cfg.drop_rate)
        # Upper-triangular mask: 1 above the diagonal = future positions.
        self.register_buffer(
            "mask", torch.triu(torch.ones(cfg.context_length, cfg.context_length), diagonal=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, num_tokens, _ = x.shape

        keys = self.W_key(x)      # (b, t, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # (b, t, n_heads, head_dim) -> (b, n_heads, t, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        scores = queries @ keys.transpose(2, 3)              # (b, n_heads, t, t)
        scores = scores.masked_fill(
            self.mask[:num_tokens, :num_tokens] > 0, float("-inf")
        )
        attn_weights = torch.softmax(scores / self.head_dim**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = (attn_weights @ values).transpose(1, 2)    # (b, t, n_heads, head_dim)
        context = context.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context)
