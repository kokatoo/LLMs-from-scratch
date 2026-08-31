"""Tests for llms_from_scratch.attention: multi-head causal attention."""
import pytest
import torch

from llms_from_scratch.attention import MultiHeadAttention
from llms_from_scratch.config import tiny_config

B, T = 2, 8
CFG = tiny_config(context_length=16)


@pytest.fixture
def x():
    torch.manual_seed(123)
    return torch.randn(B, T, CFG.emb_dim)


def test_output_shape(x):
    mha = MultiHeadAttention(CFG)
    assert mha(x).shape == (B, T, CFG.emb_dim)


def test_causality_mask(x):
    """Future positions are masked to -inf; row 0 is fully masked."""
    torch.manual_seed(5)
    mha = MultiHeadAttention(CFG)
    q = mha.W_query(x)
    k = mha.W_key(x)
    b, t, _ = x.shape
    q = q.view(b, t, CFG.n_heads, mha.head_dim).transpose(1, 2)
    k = k.view(b, t, CFG.n_heads, mha.head_dim).transpose(1, 2)
    scores = q @ k.transpose(2, 3)
    masked = scores.masked_fill(mha.mask.bool()[:t, :t], float("-inf"))
    assert torch.all(masked[:, :, 0, 1:] == float("-inf"))  # row 0: no future
    assert torch.all(torch.isfinite(masked[:, :, -1, :]))   # last row: all finite


def test_first_position_attends_only_itself(x):
    torch.manual_seed(5)
    mha = MultiHeadAttention(CFG)
    mha.eval()
    q = mha.W_query(x)
    k = mha.W_key(x)
    b, t, _ = x.shape
    q = q.view(b, t, CFG.n_heads, mha.head_dim).transpose(1, 2)
    k = k.view(b, t, CFG.n_heads, mha.head_dim).transpose(1, 2)
    scores = q @ k.transpose(2, 3)
    scores = scores.masked_fill(mha.mask.bool()[:t, :t], float("-inf"))
    weights = torch.softmax(scores / mha.head_dim**0.5, dim=-1)
    assert torch.allclose(weights[:, :, 0, 0], torch.ones(B, CFG.n_heads))


def test_gradients_flow(x):
    mha = MultiHeadAttention(CFG)
    mha(x).mean().backward()
    for layer in (mha.W_query, mha.W_key, mha.W_value, mha.out_proj):
        assert layer.weight.grad is not None


def test_eval_mode_is_deterministic(x):
    mha = MultiHeadAttention(CFG)
    mha.eval()
    assert torch.equal(mha(x), mha(x))


def test_variable_sequence_length():
    torch.manual_seed(1)
    mha = MultiHeadAttention(CFG)
    for t in (1, 4, CFG.context_length):
        y = torch.randn(B, t, CFG.emb_dim)
        assert mha(y).shape == (B, t, CFG.emb_dim)


def test_out_of_context_raises():
    mha = MultiHeadAttention(CFG)
    with pytest.raises(RuntimeError):
        mha(torch.randn(1, CFG.context_length + 1, CFG.emb_dim))
