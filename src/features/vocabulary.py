"""Freeze a deterministic vocabulary from training token sequences."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from src.data.splitter import canonical_json

SHAPE = (200, 170, 1)
POSITIONS = 34000
OOV_INDEX = 0


@dataclass(frozen=True)
class Entry:
    token: str
    term_frequency: int
    document_frequency: int


@dataclass(frozen=True)
class Vocabulary:
    entries: tuple[Entry, ...]

    def __post_init__(self) -> None:
        if len(self.entries) >= POSITIONS or len({entry.token for entry in self.entries}) != len(
            self.entries
        ):
            raise ValueError("Vocabulary exceeds capacity or has duplicate tokens")
        if any(
            not entry.token or not 1 <= entry.document_frequency <= entry.term_frequency
            for entry in self.entries
        ):
            raise ValueError("Invalid vocabulary entry")

    def index(self, *, start: int = 1) -> dict[str, int]:
        if not 1 <= start <= POSITIONS or start + len(self.entries) > POSITIONS:
            raise ValueError("Vocabulary indices exceed matrix capacity")
        return {entry.token: position for position, entry in enumerate(self.entries, start)}

    def save(self, path: Path) -> None:
        path.write_bytes(
            canonical_json(
                {
                    "version": 1,
                    "oov_index": OOV_INDEX,
                    "entries": [
                        [entry.token, entry.term_frequency, entry.document_frequency]
                        for entry in self.entries
                    ],
                }
            )
        )

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        data = json.loads(path.read_bytes())
        if data["version"] != 1 or data["oov_index"] != OOV_INDEX:
            raise ValueError("Unknown vocabulary schema")
        return cls(tuple(Entry(*entry) for entry in data["entries"]))


def fit_training(
    documents: Iterable[Iterable[str]],
    *,
    max_known_tokens: int,
    min_term_frequency: int,
) -> tuple[Vocabulary, Counter[str], int]:
    if not 0 <= max_known_tokens < POSITIONS or min_term_frequency < 1:
        raise ValueError("Invalid training vocabulary capacity or frequency threshold")
    terms: Counter[str] = Counter()
    document_counts: Counter[str] = Counter()
    count = 0
    for tokens in documents:
        occurrences = Counter(tokens)
        terms.update(occurrences)
        document_counts.update(occurrences.keys())
        count += 1
    ranked = sorted(
        (token for token, frequency in terms.items() if frequency >= min_term_frequency),
        key=lambda token: (-terms[token], token),
    )
    selected = tuple(
        Entry(token, terms[token], document_counts[token]) for token in ranked[:max_known_tokens]
    )
    return Vocabulary(selected), terms, count
