"""Tests for llms_from_scratch.config."""
import pytest

from llms_from_scratch.config import GPTConfig, gpt2_medium_config, gpt2_small_config, tiny_config

def test_field_values_are_stored():
    cfg = GPTConfig(vocab_size=100, context_length=16, emb_dim=32, n_heads=4, n_layers=1)
    assert cfg.vocab_size == 100
    assert cfg.context_length == 16
    assert cfg.emb_dim == 32
    assert cfg.n_heads == 4
    assert cfg.n_layers == 1


def test_defaults():
    cfg = GPTConfig(vocab_size=100, context_length=16, emb_dim=32, n_heads=4, n_layers=1)
    assert cfg.drop_rate == 0.1
    assert cfg.qkv_bias is False


def test_rejects_undivisible_heads():
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=100, context_length=16, emb_dim=30, n_heads=4, n_layers=1)


def test_tiny_preset_is_cpu_friendly():
    cfg = tiny_config()
    assert cfg.emb_dim % cfg.n_heads == 0
    assert cfg.n_layers == 2
    assert cfg.drop_rate == 0.1
    # Customizable vocab/context for later stages.
    assert tiny_config(vocab_size=1000, context_length=128).vocab_size == 1000


def test_gpt2_small_preset_matches_book():
    cfg = gpt2_small_config()
    assert (cfg.vocab_size, cfg.context_length, cfg.emb_dim, cfg.n_heads, cfg.n_layers) == (
        50257, 1024, 768, 12, 12,
    )
    assert cfg.drop_rate == 0.0
    assert cfg.qkv_bias is False


def test_gpt2_medium_preset():
    cfg = gpt2_medium_config()
    assert (cfg.emb_dim, cfg.n_heads, cfg.n_layers) == (1024, 16, 24)
    assert cfg.emb_dim % cfg.n_heads == 0
