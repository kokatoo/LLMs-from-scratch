"""Byte-level BPE tokenizer, built from scratch.

Built up in small steps:
  step 1: the byte vocabulary (this file so far).
"""
from __future__ import annotations


class BpeTokenizer:
    """Byte-level BPE tokenizer."""

    def __init__(self) -> None:
        # Every possible byte (0-255) is a token; larger tokens come later
        # from merging byte pairs.
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
