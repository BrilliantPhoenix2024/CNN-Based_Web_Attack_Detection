"""Sparse term counts and binary presence for a frozen vocabulary."""

from collections import Counter
from collections.abc import Iterable, Mapping

from src.features.vocabulary import OOV_INDEX


def term_counts(tokens: Iterable[str], index: Mapping[str, int]) -> Counter[int]:
    """Collect counts, placing all unknown terms into the reserved position."""
    return Counter(index.get(token, OOV_INDEX) for token in tokens)


def binary_indices(counts: Mapping[int, int]) -> tuple[int, ...]:
    """Convert term counts into the sorted zero-based positions of ones."""
    return tuple(sorted(index for index, count in counts.items() if count > 0))
