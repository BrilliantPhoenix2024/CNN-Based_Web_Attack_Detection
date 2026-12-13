"""Create and verify a frozen split against all audited equivalence keys."""

import hashlib
import json
import random
from collections import Counter

from src.data.equivalence import KEYS, Request, protected_groups

SPLITS = ("train", "validation", "test")
POLICY = "quarantine_entire_mixed_label_protected_group"


def canonical_json(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode("utf-8")


def split_checksum(manifest: dict) -> str:
    return hashlib.sha256(canonical_json(manifest)).hexdigest()


def make_split(rows: list[Request], config: dict, corpus_sha256: str) -> dict:
    ratios = config["ratios"]
    if (
        set(ratios) != set(SPLITS)
        or min(ratios.values()) <= 0
        or abs(sum(ratios.values()) - 1) > 1e-9
    ):
        raise ValueError("Expected three positive split ratios totaling one")
    if config["conflict_policy"] != POLICY:
        raise ValueError("Unsupported conflict policy")
    groups_by_label: dict[int, list[list[Request]]] = {0: [], 1: []}
    membership: dict[str, list[int]] = {name: [] for name in (*SPLITS, "quarantine")}
    for group in protected_groups(rows):
        labels = {row.label for row in group}
        if len(labels) == 1:
            groups_by_label[next(iter(labels))].append(group)
        else:
            membership["quarantine"].extend(row.sample_id for row in group)

    rng = random.Random(config["seed"])
    for groups in groups_by_label.values():
        assigned: Counter[str] = Counter()
        total = sum(map(len, groups))
        groups.sort(key=lambda group: min(row.sample_id for row in group))
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)
        for group in groups:
            name = max(SPLITS, key=lambda x: total * ratios[x] - assigned[x])
            assigned[name] += len(group)
            membership[name].extend(row.sample_id for row in group)

    return {
        "version": 1,
        "corpus_sha256": corpus_sha256,
        "sample_id": "one_based_line_number_in_pinned_export",
        "config": config,
        "membership": {name: sorted(ids) for name, ids in membership.items()},
    }


def verify_split(rows: list[Request], manifest: dict) -> dict:
    by_id = {row.sample_id: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate input sample ID")
    membership = manifest["membership"]
    if set(membership) != {*SPLITS, "quarantine"}:
        raise ValueError("Unexpected split names")
    if any(not membership[name] for name in SPLITS):
        raise ValueError("An evaluation split is empty")
    ids = [sample for members in membership.values() for sample in members]
    if len(ids) != len(set(ids)) or set(ids) != set(by_id):
        raise ValueError("Sample overlap or incomplete coverage")

    group_splits: dict[str, dict[str, set[str]]] = {name: {} for name in ("source", *KEYS)}
    class_counts = {}
    for split, members in membership.items():
        labels = Counter()
        for sample in members:
            row = by_id[sample]
            labels[str(row.label)] += 1
            for name, key in zip(group_splits, (row.source_group, *row.keys), strict=True):
                group_splits[name].setdefault(key, set()).add(split)
        class_counts[split] = {label: labels[label] for label in ("0", "1")}
    overlap = {
        name: sum(len(names) > 1 for names in group.values())
        for name, group in group_splits.items()
    }
    if any(overlap.values()):
        raise ValueError(f"Protected group overlap: {overlap}")
    excluded = set(membership["quarantine"])
    expected = {
        row.sample_id
        for group in protected_groups(rows)
        if len({member.label for member in group}) > 1
        for row in group
    }
    if excluded != expected:
        raise ValueError("Conflict quarantine differs from the declared policy")

    return {
        "manifest_sha256": split_checksum(manifest),
        "sample_overlap": 0,
        "group_overlap": overlap,
        "split_sizes": {name: len(members) for name, members in membership.items()},
        "class_counts": class_counts,
    }
