"""Audit equality of the token representations used by downstream features."""

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

from src.data.equivalence import fingerprint
from src.data.splitter import SPLITS

PARTITIONS = (*SPLITS, "quarantine")
MODES = ("sequence", "multiset", "binary_set")


def token_fingerprints(tokens: tuple[str, ...]) -> dict[str, str]:
    data = tuple(token.encode("utf-8") for token in tokens)
    ordered = tuple(sorted(data))
    return dict(
        zip(
            MODES,
            (fingerprint(*data), fingerprint(*ordered), fingerprint(*sorted(set(data)))),
            strict=True,
        )
    )


@dataclass
class Group:
    first_phase02_key: str
    members: dict[str, Counter[int]] = field(default_factory=dict)
    merges_phase02_keys: bool = False

    def add(self, partition: str, label: int, phase02_key: str) -> None:
        self.members.setdefault(partition, Counter())[label] += 1
        self.merges_phase02_keys |= phase02_key != self.first_phase02_key


class TokenAudit:
    def __init__(self) -> None:
        self.groups: dict[str, dict[str, Group]] = {mode: {} for mode in MODES}

    def add(
        self, fingerprints: dict[str, str], partition: str, label: int, phase02_key: str
    ) -> None:
        for mode, value in fingerprints.items():
            groups = self.groups[mode]
            if value not in groups:
                groups[value] = Group(phase02_key)
            groups[value].add(partition, label, phase02_key)

    def report(self) -> dict:
        return {mode: summarize(groups) for mode, groups in self.groups.items()}


def summarize(groups: dict[str, Group]) -> dict:
    by_partition = {name: Counter() for name in PARTITIONS}
    pairs = Counter(dict.fromkeys((f"{a}__{b}" for a, b in combinations(PARTITIONS, 2)), 0))
    totals = Counter(
        dict.fromkeys(
            (
                "groups",
                "repeated_groups",
                "requests_beyond_first",
                "mixed_label_groups",
                "mixed_label_requests",
                "new_mixed_label_groups",
                "mixed_label_groups_among_retained",
                "cross_partition_groups",
                "cross_retained_partition_groups",
            ),
            0,
        )
    )
    for group in groups.values():
        members = group.members
        present = [name for name in PARTITIONS if name in members]
        retained = [name for name in present if name != "quarantine"]
        counts = {name: sum(labels.values()) for name, labels in members.items()}
        size = sum(counts.values())
        mixed = len({label for labels in members.values() for label in labels}) > 1
        totals["groups"] += 1
        totals["repeated_groups"] += size > 1
        totals["requests_beyond_first"] += size - 1
        totals["mixed_label_groups"] += mixed
        totals["mixed_label_requests"] += size if mixed else 0
        totals["new_mixed_label_groups"] += mixed and group.merges_phase02_keys
        totals["mixed_label_groups_among_retained"] += (
            len({label for name in retained for label in members[name]}) > 1
        )
        totals["cross_partition_groups"] += len(present) > 1
        totals["cross_retained_partition_groups"] += len(retained) > 1
        pairs.update(f"{a}__{b}" for a, b in combinations(present, 2))
        for name, count in counts.items():
            bucket = by_partition[name]
            bucket["groups"] += 1
            bucket["requests"] += count
            bucket["repeated_groups_within_partition"] += count > 1
            bucket["mixed_groups_within_partition"] += len(members[name]) > 1
            bucket["requests_in_mixed_groups"] += count if mixed else 0
            bucket["requests_in_cross_partition_groups"] += count if len(present) > 1 else 0
    return {
        **totals,
        "pairwise_cross_partition_groups": dict(pairs),
        "by_partition": {name: dict(counts) for name, counts in by_partition.items()},
    }
