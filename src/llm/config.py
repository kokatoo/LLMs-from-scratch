"""Model configuration (book ch4): one place for architecture hyperparameters."""
from __future__ import annotations

from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int
    context_length: int
    emb_dim: int
    n_heads: int
    n_layers: int
    drop_rate: float = 0.1
    qkv_bias: bool = False

    def __post_init__(self) -> None:
        if self.emb_dim % self.n_heads != 0:
            raise ValueError(
                f"emb_dim ({self.emb_dim}) must be divisible by n_heads ({self.n_heads})"
            )


def tiny_config(vocab_size: int = 756, context_length: int = 64) -> GPTConfig:
    """Small enough to train and verify on CPU."""
    return GPTConfig(
        vocab_size=vocab_size,
        context_length=context_length,
        emb_dim=64,
        n_heads=4,
        n_layers=2,
        drop_rate=0.1,
        qkv_bias=False,
    )


def gpt2_small_config() -> GPTConfig:
    """GPT-2 small (book ch4 values; ~163M params with untied embeddings)."""
    return GPTConfig(
        vocab_size=50257,
        context_length=1024,
        emb_dim=768,
        n_heads=12,
        n_layers=12,
        drop_rate=0.0,
        qkv_bias=False,
    )


def gpt2_medium_config() -> GPTConfig:
    """GPT-2 medium."""
    return GPTConfig(
        vocab_size=50257,
        context_length=1024,
        emb_dim=1024,
        n_heads=16,
        n_layers=24,
        drop_rate=0.0,
        qkv_bias=False,
    )
