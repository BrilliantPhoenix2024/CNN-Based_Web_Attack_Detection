"""Map sparse indicators to bounded batches of label-free binary matrices."""

from collections.abc import Iterable, Iterator
from itertools import batched

import numpy as np

from src.features.bow import binary_indices, term_counts
from src.features.vocabulary import POSITIONS, SHAPE, Vocabulary


class MatrixEncoder:
    def __init__(self, vocabulary: Vocabulary) -> None:
        self.index = vocabulary.index()

    def indices(self, tokens: Iterable[str]) -> tuple[int, ...]:
        return binary_indices(term_counts(tokens, self.index))

    def matrix(self, tokens: Iterable[str]) -> np.ndarray:
        return densify((self.indices(tokens),))[0]


def densify(rows: Iterable[Iterable[int]], *, dtype: str = "uint8") -> np.ndarray:
    packed = tuple(rows)
    batch = np.zeros((len(packed), POSITIONS), dtype=dtype)
    for index, indices in enumerate(packed):
        positions = np.fromiter(indices, dtype=np.int64)
        if np.any(positions < 0) or np.any(positions >= POSITIONS):
            raise ValueError("Sparse position outside matrix capacity")
        batch[index, positions] = 1
    return batch.reshape((len(packed), *SHAPE))


def matrix_batches(
    rows: Iterable[Iterable[int]],
    batch_size: int,
    *,
    dtype: str = "uint8",
) -> Iterator[np.ndarray]:
    for group in batched(rows, batch_size):
        yield densify(group, dtype=dtype)
