"""Train and export a nanochat-compatible tiktoken tokenizer.

With the project dependencies and PyTorch installed, run from the project root:

    uv run --no-sync python -m homestead.tokenization.nanochat
"""

import argparse
import logging
import pickle
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
import tiktoken

from homestead.tokenization.bpe import BPETokenizerTrainer

logger = logging.getLogger(__name__)

# See https://github.com/karpathy/nanochat/blob/41865401f73ff1c5321ae53297bceb2b78d4c8b4/nanochat/tokenizer.py#L9-L21.
NANOCHAT_SPECIAL_TOKENS = (
    # Every document begins with a beginning-of-sequence (BOS) token.
    "<|bos|>",
    # The remaining tokens are used during fine-tuning to encode conversations.
    # These tokens mark the start and end of user messages.
    "<|user_start|>",
    "<|user_end|>",
    # These tokens mark the start and end of assistant messages.
    "<|assistant_start|>",
    "<|assistant_end|>",
    # These tokens delimit Python REPL calls from the assistant.
    "<|python_start|>",
    "<|python_end|>",
    # These tokens delimit Python REPL output returned to the assistant.
    "<|output_start|>",
    "<|output_end|>",
)

# Nanochat splits numeric runs into groups of one or two digits.
NANOCHAT_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


def make_nanochat_tokenizer_trainer(
    *,
    vocab_size: int = 32768,
    max_chars: int = 2_000_000_000,
    doc_cap: int = 10_000,
    num_workers: int = 1,
) -> BPETokenizerTrainer:
    """Build a trainer with nanochat's split pattern and special tokens."""
    return BPETokenizerTrainer.Config(
        pattern=NANOCHAT_SPLIT_PATTERN,
        special_tokens=NANOCHAT_SPECIAL_TOKENS,
        vocab_size=vocab_size,
        max_chars=max_chars,
        doc_cap=doc_cap,
        num_workers=num_workers,
    ).make()


def save_nanochat_tokenizer(encoding: tiktoken.Encoding, tokenizer_dir: Path):
    """Write the two files expected by nanochat's base trainer."""
    import torch

    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    with (tokenizer_dir / "tokenizer.pkl").open("wb") as file:
        pickle.dump(encoding, file)
    special_ids = {
        encoding.encode_single_token(token) for token in encoding.special_tokens_set
    }
    token_bytes = torch.tensor(
        [
            0
            if token_id in special_ids
            else len(encoding.decode_single_token_bytes(token_id))
            for token_id in range(encoding.n_vocab)
        ],
        dtype=torch.int32,
        device="cpu",
    )
    torch.save(token_bytes, tokenizer_dir / "token_bytes.pt")


def main(args: argparse.Namespace) -> None:
    """Train a tiktoken encoding from local nanochat Parquet shards."""
    shards = sorted(path for path in args.data_dir.glob("*.parquet") if path.is_file())
    if len(shards) < 2:
        raise SystemExit(
            f"Expected training and validation Parquet shards in {args.data_dir}"
        )

    def documents() -> Iterator[str]:
        # Match nanochat's training split, which holds out the last sorted shard.
        for shard in shards[:-1]:
            with pq.ParquetFile(shard) as parquet_file:
                for batch in parquet_file.iter_batches(columns=["text"]):
                    yield from batch.column(0).to_pylist()

    trainer = make_nanochat_tokenizer_trainer(
        vocab_size=args.vocab_size,
        max_chars=args.max_chars,
        doc_cap=args.doc_cap,
        num_workers=args.num_workers,
    )
    encoding = trainer.train(documents(), show_progress=True)
    save_nanochat_tokenizer(encoding, args.output_dir)
    logger.info(
        "Saved %s tokens to %s", f"{encoding.n_vocab:,}", args.output_dir.resolve()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Train a nanochat-compatible tiktoken tokenizer from local Parquet shards "
            "and save tokenizer.pkl and token_bytes.pt."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache/nanochat/base_data_climbmix",
        help="Directory containing nanochat's Parquet shards",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tokenizer-homestead"),
        help="Directory for tokenizer.pkl and token_bytes.pt",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32768,
        help="Vocabulary size including special tokens",
    )
    parser.add_argument(
        "--max-chars", type=int, default=2_000_000_000, help="Training character budget"
    )
    parser.add_argument(
        "--doc-cap", type=int, default=10_000, help="Maximum characters per document"
    )
    parser.add_argument(
        "--num-workers", type=int, default=6, help="Number of pre-tokenization workers"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main(args)
