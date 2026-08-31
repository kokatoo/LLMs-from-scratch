"""Byte-level BPE tokenizer, built from scratch.

Why bytes: any text (any language, emoji, even binary) is just UTF-8 bytes,
so a vocabulary of all 256 bytes can encode *anything* with no unknown
tokens. Later, frequent byte pairs are merged into larger subword tokens for
efficiency, but unseen text always falls back to plain bytes.

Built up in small steps:
  step 1: the byte vocabulary (done).
  step 2: encode/decode on plain bytes (done).
  step 3: train() merges frequent byte pairs (done).
  step 4: special tokens (this file so far).
"""
from __future__ import annotations

import re
from collections import Counter


def get_stats(ids: list[int]) -> Counter[tuple[int, int]]:
    """Count how often each adjacent pair of ids appears."""
    return Counter(zip(ids, ids[1:]))


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    new_ids: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


class BpeTokenizer:
    """Byte-level BPE tokenizer."""

    def __init__(self, special_tokens: list[str] | None = None) -> None:
        # Every possible byte (0-255) is a token; larger tokens come from
        # merging byte pairs in train().
        self.vocab: dict[int, bytes] = {}
        for i in range(256):
            self.vocab[i] = bytes([i])
        # pair -> new token id, in merge order (lower id = earlier merge).
        self.merges: dict[tuple[int, int], int] = {}
        # Special tokens get their own ids above all merges.
        self.special_tokens: list[str] = special_tokens or []
        self.special_ids: dict[str, int] = {}
        self._reserve_specials()

    def _reserve_specials(self) -> None:
        """Special ids sit above the byte + merge ids (highest ids)."""
        for i, tok in enumerate(self.special_tokens):
            self.special_ids[tok] = 256 + self.num_merges + i

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    @property
    def num_merges(self) -> int:
        return len(self.merges)

    def train(self, text: str, num_merges: int) -> None:
        """Learn `num_merges` merges: repeatedly fuse the most frequent
        adjacent pair into a new token id."""
        ids = list(text.encode("utf-8"))
        for new_id in range(256, 256 + num_merges):
            stats = get_stats(ids)
            if not stats:
                break  # text fully collapsed; no pairs left to merge
            # Most frequent pair wins; ties go to the first occurrence
            # (dicts keep insertion order, so max() picks the first max).
            pair = max(stats, key=lambda p: stats[p])
            ids = merge(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

        self._reserve_specials()  # merges changed, so special ids moved

    def encode(self, text: str) -> list[int]:
        """Text -> ids: special tokens become single ids, everything else
        goes through the learned merges (lowest rank first)."""
        ids: list[int] = []
        for segment in self._split_specials(text):
            if segment in self.special_ids:
                ids.append(self.special_ids[segment])
                continue
            byte_ids = list(segment.encode("utf-8"))
            while len(byte_ids) >= 2:
                stats = get_stats(byte_ids)
                # Lowest merge rank wins: earlier merges take priority.
                pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                byte_ids = merge(byte_ids, pair, self.merges[pair])
            ids.extend(byte_ids)

        return ids

    def _split_specials(self, text: str) -> list[str]:
        """Split text so special tokens come back as whole segments."""
        if not self.special_tokens:
            return [text]
        pattern = "|".join(
            re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)
        )

        return re.split(f"({pattern})", text)

    def decode(self, ids: list[int]) -> str:
        """Token ids -> text. Special ids become their strings, byte/merge
        ids become bytes; unknown ids are skipped."""
        base = 256 + self.num_merges
        id_to_special = {i: t for t, i in self.special_ids.items()}
        parts: list[bytes] = []
        for i in ids:
            if base <= i < base + len(self.special_tokens):
                parts.append(id_to_special.get(i, "").encode("utf-8"))
            else:
                parts.append(self.vocab.get(i, b""))

        return b"".join(parts).decode("utf-8", errors="replace")
