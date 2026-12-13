"""Deterministic OOV and full hashing alternatives for binary feature maps."""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from src.features.matrix_encoder import densify
from src.features.vocabulary import POSITIONS, Vocabulary


@dataclass(frozen=True)
class Strategy:
    mode: str
    buckets: int
    known_capacity: int
    paper_similarity_rank: int

    def __post_init__(self) -> None:
        if self.mode == "drop":
            valid = self.buckets == 0 and self.known_capacity == POSITIONS - 1
        elif self.mode == "bucket":
            valid = (
                1 <= self.buckets < POSITIONS and self.known_capacity == POSITIONS - self.buckets
            )
        else:
            valid = (
                self.mode == "full_hash" and self.buckets == POSITIONS and self.known_capacity == 0
            )
        if not valid:
            raise ValueError("Invalid strategy capacity or mode")


def stable_bucket(token: str, buckets: int, seed: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), key=seed.to_bytes(8, "little"), digest_size=8)
    return int.from_bytes(digest.digest(), "little") % buckets


class OOVEncoder:
    def __init__(self, strategy: Strategy, seed: int, vocabulary: Vocabulary | None) -> None:
        self.strategy = strategy
        self.seed = seed
        if (vocabulary is None) != (strategy.mode == "full_hash"):
            raise ValueError("Dictionary strategies require exactly one fitted vocabulary")
        if vocabulary is not None and len(vocabulary.entries) > strategy.known_capacity:
            raise ValueError("Dictionary overlaps reserved capacity")
        self.known = (
            {}
            if vocabulary is None
            else vocabulary.index(
                start=max(1, strategy.buckets),
            )
        )

    def position(self, token: str) -> int | None:
        index = self.known.get(token)
        if index is not None or self.strategy.mode == "drop":
            return index
        return stable_bucket(token, self.strategy.buckets, self.seed)

    def indices(self, tokens: Iterable[str]) -> tuple[int, ...]:
        features = (self.position(token) for token in tokens)
        return tuple(sorted({position for position in features if position is not None}))

    def matrix(self, tokens: Iterable[str]) -> np.ndarray:
        return densify((self.indices(tokens),))[0]
