"""Train a byte-level BPE tokenizer from raw documents.

Training consistents of 3 main steps. The core precedure is in `_train_bpe_vocab`.
1) Vocab initialization: initial vocab is one token for each of the 256 byte values.
2) Pre-tokenization: Split each document into pre-tokens using a regex and count identical pre-tokens.
Index which pre-tokens contain each adjacent pair so merges only need to update affected entries.
3) Compute merged: Repeatedly merge the most frequent adjacent pair within pre-tokens.
Stop when the vocabulary reaches its target size or no pairs remain.
"""

import heapq
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched

import regex
import tiktoken
from configgle import Fig
from tqdm import tqdm


class MaxHeapEntry:
    """Wrapper class for max heap entry."""

    def __init__(
        self,
        count: int,
        pair: tuple[bytes, bytes],
        version: int,
        token_ids_by_bytes: dict[bytes, int],
    ):
        self.count = count
        self.pair = pair
        self.version = version
        self.pair_ids = (token_ids_by_bytes[pair[0]], token_ids_by_bytes[pair[1]])

    def __lt__(self, other: MaxHeapEntry):
        # rustbpe prefers the lowest pair of token IDs when counts tie.
        return (-self.count, self.pair_ids, -self.version) < (
            -other.count,
            other.pair_ids,
            -other.version,
        )


def sequence_contains_pair(
    sequence: tuple[bytes, ...], pair: tuple[bytes, bytes]
) -> bool:
    """Returns True if the sequence contains the pair, False otherwise."""
    for i in range(len(sequence) - 1):
        if sequence[i] == pair[0] and sequence[i + 1] == pair[1]:
            return True
    return False


def merge_subtokens(
    subtokens: tuple[bytes, ...], merged_tokens: tuple[bytes, bytes]
) -> tuple[
    bool,
    tuple[bytes, ...] | None,
    dict[tuple[bytes, bytes], int] | None,
    dict[tuple[bytes, bytes], int] | None,
]:
    """Merges contiguous subsequence(s) in subtokens together, if subsequence(s) of merged_tokens exist.

    For example: if subtokens is ("l", "o", "w", "e", "s", "t") and merged_tokens is ("s", "t"), then we get the return value of
    True, ("l", "o", "w", "e", "st"), {("e", "st"): 1}, {("e", "s"): 1, ("s", "t"): 1}

    Args:
        subtokens: Subtokens of a word (pretokenization token).
        merged_tokens: Byte pair to merge.

    Returns:
        A tuple of 4 elements.
        The first element is a bool indicating if a merge was performed at all. If there are no merges, the rest of the tuple elements will all be None.
        The second element is the new subtokens after merged_tokens have been merged.
        The third element is a dict mapping new pairs of bytes added that were absent from the original subtokens to the count of each.
        The fourth element is a dict mapping pairs of bytes that were present in the original subtokens that are now reduced (removed or decreased in freq) to the count of each.
    """
    merged_token_concat = merged_tokens[0] + merged_tokens[1]
    new_subtokens = []
    i = 0
    while i < len(subtokens):
        if subtokens[i] == merged_tokens[0] and (
            i + 1 < len(subtokens) and subtokens[i + 1] == merged_tokens[1]
        ):
            new_subtokens.append(merged_token_concat)
            i += 2
        else:
            new_subtokens.append(subtokens[i])
            i += 1

    if len(new_subtokens) == len(subtokens):
        return False, None, None, None

    old_pairs, new_pairs = Counter(), Counter()
    for i in range(len(subtokens) - 1):
        old_pairs[(subtokens[i], subtokens[i + 1])] += 1

    for i in range(len(new_subtokens) - 1):
        new_pairs[(new_subtokens[i], new_subtokens[i + 1])] += 1

    # Compare the pair counts before and after the merge to find what changed.
    added_pairs = new_pairs - old_pairs
    removed_pairs = old_pairs - new_pairs
    return True, tuple(new_subtokens), added_pairs, removed_pairs


def update_tables_after_merge(
    pair_counts: defaultdict[tuple[bytes, bytes], int],
    merged_tokens: tuple[bytes, bytes],
    frequency_table: defaultdict[tuple[bytes, ...], int],
    pair_to_pretokens: defaultdict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
    pair_counts_heap: list[MaxHeapEntry],
    pair_counts_version: defaultdict[tuple[bytes, bytes], int],
    token_ids_by_bytes: dict[bytes, int],
):
    """Update tables in-place after a merge has occurred.

    Args:
        pair_counts: Frequency of pairs of bytes in the corpus.
        merged_tokens: Pair of bytes that was merged.
        frequency_table: Frequency of pretokenization tokens in the corpus. Pretokenization tokens are represented as a tuple of bytes.
        pair_to_pretokens: Maps byte pair to words (pretokens) that contains the byte pair. Each word is a tuple[bytes, ...] that can be used to index frequency_table.
        pair_counts_heap: Heap of MaxHeapEntry objects, which are used to efficiently get the most frequent pair.
        pair_counts_version: Maps byte pair to the current version of the pair. Used to lazily remove stale pairs from the heap.
    """
    cached_subtokens = pair_to_pretokens[merged_tokens].copy()
    for subtokens in cached_subtokens:
        merged, new_subtokens, added_pairs, removed_pairs = merge_subtokens(
            subtokens, merged_tokens
        )
        if merged:
            assert (
                new_subtokens is not None
                and added_pairs is not None
                and removed_pairs is not None
            )
            subtokens_freq = frequency_table[subtokens]

            for added_pair, count in added_pairs.items():
                pair_counts[added_pair] += subtokens_freq * count
                pair_to_pretokens[added_pair].add(new_subtokens)
                pair_counts_version[added_pair] += 1
                heapq.heappush(
                    pair_counts_heap,
                    MaxHeapEntry(
                        pair_counts[added_pair],
                        added_pair,
                        pair_counts_version[added_pair],
                        token_ids_by_bytes,
                    ),
                )

            for removed_pair, count in removed_pairs.items():
                pair_counts[removed_pair] -= subtokens_freq * count
                pair_counts_version[removed_pair] += 1
                heapq.heappush(
                    pair_counts_heap,
                    MaxHeapEntry(
                        pair_counts[removed_pair],
                        removed_pair,
                        pair_counts_version[removed_pair],
                        token_ids_by_bytes,
                    ),
                )
                # We handle all removals/additions from pair_to_pretokens cache in the next section.

            frequency_table[new_subtokens] = frequency_table.pop(subtokens)
            # The old subtokens might still be referenced by other pairs in this word unaffected by the merge itself,
            # so we will need to update those pair_to_pretokens mapping as well.
            # For example, merging (a, b) in (a, b, c, d) leaves the count of (c, d) unchanged,
            # but its pair_to_pretokens entry must now point to (ab, c, d).
            for i in range(len(subtokens) - 1):
                old_pair = (subtokens[i], subtokens[i + 1])
                if subtokens in pair_to_pretokens[old_pair]:
                    pair_to_pretokens[old_pair].remove(subtokens)
                    # A pair that is decremented in count is still in removed_pair, so we must also ensure the new tokenization is in pair_to_pretokens.
                    if old_pair not in removed_pairs or sequence_contains_pair(
                        new_subtokens, old_pair
                    ):
                        pair_to_pretokens[old_pair].add(new_subtokens)

                if len(pair_to_pretokens[old_pair]) == 0:
                    del pair_to_pretokens[old_pair]


def _count_pretokens(documents: Iterable[str], pattern: str) -> Counter[str]:
    split = regex.compile(pattern)
    counts: Counter[str] = Counter()
    for document in documents:
        counts.update(match.group() for match in split.finditer(document))
    return counts


def _train_bpe_vocab(
    documents: Iterable[str],
    pattern: str,
    target_size: int,
    num_workers: int,
    *,
    show_progress: bool = False,
) -> dict[bytes, int]:
    """Learn a byte-level BPE vocabulary from regex matches within each document.

    Pre-token counts can be collected in parallel across documents. Merges
    are learned sequentially by descending pair frequency, with ties going
    to the lexicographically smallest pair of current token IDs.

    The returned mapping assigns token IDs 0 through 255 to individual bytes
    and higher IDs to merges in learned order. Lower merge IDs take precedence
    during encoding. Training stops at `target_size` entries or when no pairs
    remain. Special tokens are assigned separately.
    """
    token_ids_by_bytes = {bytes([byte]): byte for byte in range(256)}
    if num_workers == 1:
        counts = _count_pretokens(documents, pattern)
    else:
        # Keep document boundaries intact and limit how much input is queued.
        count_batch = partial(_count_pretokens, pattern=pattern)
        counts = Counter()
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for batch_counts in pool.map(
                count_batch, batched(documents, 256), buffersize=2 * num_workers
            ):
                counts.update(batch_counts)

    frequency_table = defaultdict(
        int,
        {
            tuple(bytes([byte]) for byte in pretoken.encode("utf-8")): count
            for pretoken, count in counts.items()
        },
    )
    del counts

    # Merges.
    # Maps byte pair to frequency in entire corpus.
    pair_counts = defaultdict(int)
    # Maps byte pair to words (pretokens) that contains the byte pair.
    # Each word is a tuple[bytes, ...] that can be used to index frequency_table.
    pair_to_pretokens = defaultdict(set[tuple[bytes, ...]])
    for bytes_tup, count in frequency_table.items():
        for start in range(len(bytes_tup) - 1):
            pair = (bytes_tup[start], bytes_tup[start + 1])
            pair_counts[pair] += count
            pair_to_pretokens[pair].add(bytes_tup)

    # Build a heap of pairs to efficiently get the most frequent pair.
    # heap cannot efficiently update the frequency of a pair, so we use versioning and lazily remove stale pairs.
    pair_counts_heap = [
        MaxHeapEntry(count, pair, 1, token_ids_by_bytes)
        for pair, count in pair_counts.items()
    ]
    heapq.heapify(pair_counts_heap)
    pair_counts_version = defaultdict(int)
    for pair in pair_counts:
        pair_counts_version[pair] = 1

    with tqdm(
        total=target_size - len(token_ids_by_bytes),
        desc="Learning BPE merges",
        unit="merge",
        disable=not show_progress,
    ) as progress:
        while len(token_ids_by_bytes) < target_size:
            most_frequent_pair = None
            while len(pair_counts_heap):
                greatest_heap_element = heapq.heappop(pair_counts_heap)
                # Ensure that pair is still in pair_counts since it could be stale.
                if greatest_heap_element.pair not in pair_counts:
                    continue

                # Ensure that the version of the pair is still current since it could be stale.
                if (
                    greatest_heap_element.version
                    != pair_counts_version[greatest_heap_element.pair]
                ):
                    continue

                most_frequent_pair = greatest_heap_element.pair
                break

            if most_frequent_pair is None or pair_counts[most_frequent_pair] <= 0:
                break
            token_ids_by_bytes[most_frequent_pair[0] + most_frequent_pair[1]] = len(
                token_ids_by_bytes
            )

            update_tables_after_merge(
                pair_counts=pair_counts,
                merged_tokens=most_frequent_pair,
                frequency_table=frequency_table,
                pair_to_pretokens=pair_to_pretokens,
                pair_counts_heap=pair_counts_heap,
                pair_counts_version=pair_counts_version,
                token_ids_by_bytes=token_ids_by_bytes,
            )

            # The merge replaced every occurrence of this pair.
            del pair_counts[most_frequent_pair]
            progress.update(1)

    return token_ids_by_bytes


class BPETokenizerTrainer:
    """Learn a byte-level BPE vocabulary and use tiktoken for encoding."""

    class Config(Fig["BPETokenizerTrainer"]):
        """Configure byte-level BPE training.

        Attributes:
            vocab_size: Target vocabulary size including all 256 byte tokens,
                learned tokens, and special tokens.
            pattern: Regex that splits each document into spans for BPE.
                Training and encoding both use this pattern.
            special_tokens: Reserved strings in token ID order. Their IDs
                follow the byte and learned tokens.
            max_chars: Corpus character budget after applying `doc_cap`.
                The document that takes the total over budget is included.
                `None` uses the entire corpus.
            doc_cap: Maximum characters taken from each document. `None`
                keeps each document in full.
            num_workers: Number of workers for pre-tokenization. With one
                worker, pre-tokenization runs in the calling process.
        """

        vocab_size: int
        pattern: str
        special_tokens: tuple[str, ...]
        max_chars: int | None = None
        doc_cap: int | None = None
        num_workers: int = 1

    def __init__(self, config: Config):
        if config.num_workers < 1:
            raise ValueError("num_workers must be at least 1.")
        self.config = config

    def _training_documents(self, documents: Iterable[str]) -> Iterable[str]:
        total_chars = 0
        for document in documents:
            document = document[: self.config.doc_cap]
            total_chars += len(document)
            yield document
            if (
                self.config.max_chars is not None
                and total_chars > self.config.max_chars
            ):
                break

    def train(
        self, documents: Iterable[str], *, show_progress: bool = False
    ) -> tiktoken.Encoding:
        """Train on raw documents in their input order."""
        target_size = self.config.vocab_size - len(self.config.special_tokens)
        if target_size < 256:
            raise ValueError(
                "The vocabulary must fit all 256 bytes and special tokens."
            )

        token_ids_by_bytes = _train_bpe_vocab(
            self._training_documents(documents),
            self.config.pattern,
            target_size,
            self.config.num_workers,
            show_progress=show_progress,
        )
        return tiktoken.Encoding(
            name="python_bpe",
            pat_str=self.config.pattern,
            mergeable_ranks=token_ids_by_bytes,
            special_tokens={
                token: len(token_ids_by_bytes) + offset
                for offset, token in enumerate(self.config.special_tokens)
            },
        )
