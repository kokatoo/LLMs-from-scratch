"""Tests for llms_from_scratch.tokenizer: byte vocab, encode/decode, BPE merges, specials."""
import itertools

import pytest

from llms_from_scratch.tokenizer import BpeTokenizer, get_stats, merge


def _diverse_corpus() -> str:
    """Deterministic, diverse text so 500 merges are actually reachable."""
    subjects = ["the quick fox", "the lazy dog", "five wizards", "a mad boxer", "the sphinx"]
    verbs = ["jumps over", "vexes", "punches", "judges", "dodges"]
    objects = ["the lazy dog", "the quiet owl", "every vow", "a gloved jaw", "the jumping zebra"]
    tails = ["quickly.", "quietly.", "at dawn.", "without fail.", "in the rain."]
    return " ".join(
        f"{s} {v} {o} {t}"
        for s, v, o, t in itertools.product(subjects, verbs, objects, tails)
    )


DIVERSE = _diverse_corpus()


def test_initial_vocab_is_bytes():
    tok = BpeTokenizer()
    assert tok.vocab_size == 256
    assert tok.vocab[0] == b"\x00"
    assert tok.vocab[65] == b"A"
    assert tok.vocab[255] == b"\xff"
    assert len(set(tok.vocab.values())) == 256  # all 256 tokens are distinct


def test_encode_ascii_is_byte_ids():
    assert BpeTokenizer().encode("Hello") == [72, 101, 108, 108, 111]


def test_encode_unicode_is_utf8_bytes():
    # "café": é is two UTF-8 bytes (c3 a9).
    assert BpeTokenizer().encode("café") == [99, 97, 102, 195, 169]


@pytest.mark.parametrize("text", ["Hello, world!", "café naïve", "🚀🎉", "", "a\nb\tc"])
def test_round_trip(text):
    tok = BpeTokenizer()
    assert tok.decode(tok.encode(text)) == text


def test_decode_skips_unknown_ids():
    tok = BpeTokenizer()
    assert tok.decode([65, 9999, 66]) == "AB"  # 9999 not in vocab


def test_decode_replaces_invalid_utf8():
    tok = BpeTokenizer()
    # b"\xff" is not valid UTF-8 -> replacement character.
    assert tok.decode([255, 65]) == "\ufffdA"


class TestBpeHelpers:
    def test_get_stats_counts_adjacent_pairs(self):
        stats = get_stats([1, 2, 2, 3])
        assert stats[(1, 2)] == 1
        assert stats[(2, 2)] == 1
        assert stats[(2, 3)] == 1

    def test_get_stats_empty_and_single(self):
        assert get_stats([]) == {}
        assert get_stats([5]) == {}

    def test_merge_replaces_all_occurrences(self):
        assert merge([1, 2, 2, 3, 2, 1], (2, 1), 9) == [1, 2, 2, 3, 9]
        assert merge([1, 2, 3], (2, 1), 9) == [1, 2, 3]  # absent pair is a no-op


class TestTrain:
    def test_train_grows_vocab(self):
        tok = BpeTokenizer()
        tok.train(DIVERSE, num_merges=500)
        assert tok.num_merges == 500
        assert tok.vocab_size == 256 + 500

    def test_train_is_deterministic(self):
        a, b = BpeTokenizer(), BpeTokenizer()
        a.train(DIVERSE, num_merges=200)
        b.train(DIVERSE, num_merges=200)
        assert a.merges == b.merges
        assert a.vocab == b.vocab

    def test_merges_follow_frequency(self):
        tok = BpeTokenizer()
        tok.train("aaaaab", num_merges=2)
        # "aa" (4x) merges first; the remaining "aaa" then merges as (256, 256).
        assert tok.merges[(97, 97)] == 256
        assert tok.merges[(256, 256)] == 257

    def test_train_stops_when_text_collapses(self):
        tok = BpeTokenizer()
        tok.train("ab", num_merges=100)
        # "ab" has one adjacent pair -> one merge, then the text is a single
        # token and training stops instead of inventing more merges.
        assert tok.num_merges == 1
        assert tok.vocab_size == 257


class TestEncodeWithMerges:
    @pytest.fixture(scope="module")
    def tok(self):
        # Trained once for the whole class (500-merge training is slow).
        t = BpeTokenizer()
        t.train(DIVERSE, num_merges=500)
        return t

    def test_encode_compresses_common_sequences(self, tok):
        text = "the quick fox jumps over the lazy dog"
        raw = len(text.encode("utf-8"))
        assert len(tok.encode(text)) < raw  # merges shrink common phrases

    @pytest.mark.parametrize("text", ["the lazy dog.", "five wizards at dawn.", "🚀 unicode café", ""])
    def test_round_trip_after_training(self, tok, text):
        assert tok.decode(tok.encode(text)) == text

    def test_vocab_size_matches_merges(self, tok):
        assert tok.vocab_size == 256 + 500


class TestSpecialTokens:
    def test_special_ids_above_merges(self):
        tok = BpeTokenizer(special_tokens=["<|endoftext|>"])
        tok.train(DIVERSE, num_merges=100)
        assert tok.special_ids["<|endoftext|>"] == 256 + tok.num_merges

    def test_vocab_size_includes_specials(self):
        tok = BpeTokenizer(special_tokens=["<|endoftext|>"])
        tok.train(DIVERSE, num_merges=100)
        assert tok.vocab_size == 256 + 100 + 1

    def test_round_trip_with_specials(self):
        tok = BpeTokenizer(special_tokens=["<|endoftext|>"])
        tok.train(DIVERSE, num_merges=100)
        text = "the lazy dog.<|endoftext|>the quick fox."
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        assert ids.count(tok.special_ids["<|endoftext|>"]) == 1

    def test_multiple_specials(self):
        tok = BpeTokenizer(special_tokens=["<|endoftext|>", "<|pad|>"])
        tok.train(DIVERSE, num_merges=50)
        text = "a<|pad|>b<|endoftext|>"
        assert tok.decode(tok.encode(text)) == text

    def test_untrained_special_ids(self):
        tok = BpeTokenizer(special_tokens=["<|endoftext|>"])
        assert tok.special_ids["<|endoftext|>"] == 256
        assert tok.vocab_size == 257
