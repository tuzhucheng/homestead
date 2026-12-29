import pytest

from homestead.tokenization.bpe import BPETokenizerTrainer, merge_subtokens


def test_merge_subtokens_counts_overlapping_pairs():
    merged, subtokens, added, removed = merge_subtokens((b"a",) * 5, (b"a", b"a"))

    assert merged
    assert subtokens == (b"aa", b"aa", b"a")
    assert added == {(b"aa", b"aa"): 1, (b"aa", b"a"): 1}
    assert removed == {(b"a", b"a"): 4}


def test_later_merge_finds_updated_pretokens():
    trainer = BPETokenizerTrainer.Config(
        pattern=r"[a-z]+",
        special_tokens=(),
        vocab_size=259,
    ).make()

    # ab wins first (4 occurrences), then cd (3). The cd index must
    # include the updated sequence (ab, c, d) for abcd to be learned.
    encoding = trainer.train(["abcd abcd ab ab cd"])

    assert [encoding.decode_single_token_bytes(i) for i in range(256, 259)] == [
        b"ab",
        b"cd",
        b"abcd",
    ]
    assert encoding.encode_ordinary("abcd") == [258]


def test_tied_pairs_are_ordered_by_token_id():
    trainer = BPETokenizerTrainer.Config(
        pattern=r"[a-z]+",
        special_tokens=(),
        vocab_size=258,
    ).make()

    encoding = trainer.train(["za", "ab"])

    assert encoding.decode_single_token_bytes(256) == b"ab"
    assert encoding.decode_single_token_bytes(257) == b"za"


def test_empty_corpus_preserves_byte_fallback_and_special_token_order():
    trainer = BPETokenizerTrainer.Config(
        pattern=r"[\s\S]+",
        special_tokens=("<|start|>", "<|end|>"),
        vocab_size=300,
    ).make()

    encoding = trainer.train([])
    text = "café 🐍"

    assert encoding.n_vocab == 258
    assert encoding.encode_single_token("<|start|>") == 256
    assert encoding.encode_single_token("<|end|>") == 257
    assert encoding.encode_ordinary(text) == list(text.encode("utf-8"))
    assert encoding.decode(encoding.encode_ordinary(text)) == text


def test_vocabulary_must_fit_bytes_and_special_tokens():
    trainer = BPETokenizerTrainer.Config(
        pattern=r"[a-z]+",
        special_tokens=("<|start|>",),
        vocab_size=256,
    ).make()

    with pytest.raises(ValueError, match="all 256 bytes and special tokens"):
        trainer.train(["abc"])


def test_training_limits_preserve_document_boundaries():
    trainer = BPETokenizerTrainer.Config(
        pattern=r"[a-z]+",
        special_tokens=(),
        vocab_size=260,
        doc_cap=2,
        max_chars=2,
    ).make()

    # The second capped document crosses the limit and is included.
    encoding = trainer.train(iter(["abzz", "cdzz", "zz"]))

    assert encoding.n_vocab == 258
    assert encoding.decode_single_token_bytes(256) == b"ab"
    assert encoding.decode_single_token_bytes(257) == b"cd"
    assert encoding.encode_ordinary("abcd") == [256, 257]
