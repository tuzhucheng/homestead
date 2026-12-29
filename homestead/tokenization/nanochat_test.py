import pytest

from homestead.tokenization.nanochat import make_nanochat_tokenizer_trainer


@pytest.mark.parametrize("num_workers", [1, 2])
def test_nanochat_merge_ranks(num_workers: int):
    documents = [
        "Aren't YOU? 1234567\n café 中文 🐍",
        "ababab aaa aa 1234\r\n   ",
        "ab ac",
        "a b",
        "bbb!\t",
    ] * 103
    trainer = make_nanochat_tokenizer_trainer(
        vocab_size=279,
        num_workers=num_workers,
    )

    encoding = trainer.train(iter(documents))

    # Learned bytes in rank order from rustbpe 0.1.0 on this corpus.
    assert [encoding.decode_single_token_bytes(i) for i in range(256, 270)] == [
        b"ab",
        b" a",
        b"  ",
        b"12",
        b"34",
        b"bb",
        b"abab",
        b" aa",
        b"\r\n",
        b" Y",
        b" b",
        b" c",
        b" \xe4",
        b" \xf0",
    ]
    assert encoding.encode_single_token("<|bos|>") == 270
    assert encoding.n_vocab == 279
