"""Tests for llm.tokenizer, step 1: the byte vocabulary."""
from llm.tokenizer import BpeTokenizer


def test_initial_vocab_is_bytes():
    tok = BpeTokenizer()
    assert tok.vocab_size == 256
    assert tok.vocab[0] == b"\x00"
    assert tok.vocab[65] == b"A"
    assert tok.vocab[255] == b"\xff"
    assert len(set(tok.vocab.values())) == 256  # all 256 tokens are distinct
