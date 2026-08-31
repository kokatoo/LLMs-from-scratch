"""Minimal usage demo: config + BPE tokenizer."""
from llms_from_scratch.config import tiny_config
from llms_from_scratch.tokenizer import BpeTokenizer

# --- config ---
cfg = tiny_config()
print("config:", cfg)

# --- tokenizer: before training (plain bytes only) ---
tok = BpeTokenizer()
print("vocab size (before train):", tok.vocab_size)

text = "the quick fox jumps over the lazy dog"
print("raw bytes ids:  ", len(tok.encode(text)), "tokens")

# --- train: learn merges from a corpus ---
corpus = (
    "the lazy dog jumps over the quick fox. the quick fox dodges the lazy dog. "
    "the lazy dog jumps over the quick fox quickly. the quick fox jumps."
)
tok.train(corpus, num_merges=100)
print("vocab size (after train):", tok.vocab_size, "| merges:", tok.num_merges)

ids = tok.encode(text)
print("merged ids:     ", len(ids), "tokens")
print("round-trip ok:  ", tok.decode(ids) == text)

# --- special tokens ---
tok3 = BpeTokenizer(special_tokens=["<|endoftext|>"])
tok3.train(corpus, num_merges=100)
s = "the quick fox<|endoftext|>"
print("special ids:    ", tok3.encode(s))
print("special round-trip:", tok3.decode(tok3.encode(s)) == s)

# --- multi-head causal attention ---
import torch

from llms_from_scratch.attention import MultiHeadAttention

attn = MultiHeadAttention(cfg)
x = torch.randn(2, 8, cfg.emb_dim)  # (batch, tokens, emb_dim)
out = attn(x)
print("attention in:   ", tuple(x.shape), "-> out:", tuple(out.shape))
print("causal mask row 0:", attn.mask[0].tolist())
