"""Measure exact binary feature ambiguity without fitting a classifier."""

import io
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.eda import describe
from src.data.loader import file_sha256
from src.features.oov_encoder import OOVEncoder
from src.features.vocabulary import POSITIONS
from src.preprocessing.token_audit import Group, summarize


@dataclass(frozen=True)
class Observation:
    sample_id: int
    source_group: str
    label: int
    tokens: tuple[str, ...]
    original_set: str


def ambiguity_floor(groups: dict[tuple[int, ...], Group], partitions=None) -> int:
    result = 0
    for group in groups.values():
        counts: Counter[int] = Counter()
        for partition, labels in group.members.items():
            if partitions is None or partition in partitions:
                counts.update(labels)
        result += min(counts[0], counts[1])
    return result


def group_report(groups: dict[tuple[int, ...], Group]) -> dict:
    report = summarize(groups)
    return {
        **report,
        "distinct_token_set_mergers": sum(group.merges_phase02_keys for group in groups.values()),
        "ambiguity_floor": ambiguity_floor(groups),
        "ambiguity_floor_train_validation": ambiguity_floor(groups, {"train", "validation"}),
        "ambiguity_floor_retained": ambiguity_floor(groups, {"train", "validation", "test"}),
    }


def coverage_summary(observed: Counter[str], encoder: OOVEncoder) -> dict:
    full_hash = encoder.strategy.mode == "full_hash"
    words = observed if full_hash else {k: v for k, v in observed.items() if k not in encoder.known}
    occupancy = Counter(index for token in words if (index := encoder.position(token)) is not None)
    total = observed.total()
    unknown = None if full_hash else sum(words.values())
    covered = None if full_hash else total - unknown
    bins = encoder.strategy.buckets
    return {
        "token_occurrences": total,
        "unique_tokens": len(observed),
        "known_occurrences": covered,
        "oov_occurrences": unknown,
        "oov_rate": unknown / total if unknown is not None and total else None,
        "coverage_rate": covered / total if covered is not None and total else None,
        "distinct_tokens_mapped_to_buckets": occupancy.total(),
        "occupied_hash_or_oov_positions": len(occupancy),
        "active_oov_buckets": None if full_hash else len(occupancy),
        "available_hash_or_oov_positions": bins,
        "bucket_utilization": len(occupancy) / bins if bins else None,
        "largest_bucket_distinct_tokens": max(occupancy.values(), default=0),
        "bucket_occupancy_histogram": dict(Counter(str(freq) for freq in occupancy.values())),
    }


def evaluate(
    records: dict[str, list[Observation]],
    encoder: OOVEncoder,
    output: Path | None = None,
) -> tuple[dict, float]:
    groups: dict[tuple[int, ...], Group] = {}
    seen: set[int] = set()
    source_groups: dict[str, str] = {}
    partitions = {}
    combined: Counter[str] = Counter()
    seconds = 0.0
    for partition, observations in records.items():
        indptr, active = [0], []
        observed: Counter[str] = Counter()
        lengths = []
        affected = 0
        for row in observations:
            if row.sample_id in seen:
                raise ValueError("Sample is duplicated across encoded partitions")
            if source_groups.setdefault(row.source_group, partition) != partition:
                raise ValueError("Source group crossed partitions")
            seen.add(row.sample_id)
            observed.update(row.tokens)
            affected += bool(
                encoder.strategy.mode != "full_hash"
                and any(token not in encoder.known for token in row.tokens)
            )
            start = time.perf_counter()
            indices = encoder.indices(row.tokens)
            seconds += time.perf_counter() - start
            active.extend(indices)
            indptr.append(len(active))
            lengths.append(len(indices))
            if indices not in groups:
                groups[indices] = Group(row.original_set)
            groups[indices].add(partition, row.label, row.original_set)
        combined += observed

        offsets = np.asarray(indptr, dtype="<u4")
        indices = np.asarray(active, dtype="<u2")
        archive = io.BytesIO()
        np.savez_compressed(archive, indptr=offsets, indices=indices)
        encoded = archive.getvalue()
        if output is not None:
            target = output / f"{partition}_sparse.npz"
            target.write_bytes(encoded)
            artifact = {"file": target.name, "sha256": file_sha256(target)}
        else:
            artifact = {}
        count = len(observations)
        partitions[partition] = {
            **coverage_summary(observed, encoder),
            "requests": count,
            "requests_with_oov": None if encoder.strategy.mode == "full_hash" else affected,
            "active_positions": describe(lengths),
            "empty_matrices": lengths.count(0),
            "mean_sparsity": 1 - len(active) / (count * POSITIONS),
            "sparse_array_bytes": offsets.nbytes + indices.nbytes,
            "compressed_bytes": len(encoded),
            **artifact,
        }
    return {
        "known_tokens": len(encoder.known),
        "combined_token_statistics": coverage_summary(combined, encoder),
        "partitions": partitions,
        "sparse_array_bytes": sum(item["sparse_array_bytes"] for item in partitions.values()),
        "compressed_bytes": sum(item["compressed_bytes"] for item in partitions.values()),
        "uint8_64_matrix_batch_bytes": 64 * POSITIONS,
        "float32_64_matrix_batch_bytes": 64 * POSITIONS * 4,
        "unique_sample_ids": len(seen),
        "unique_source_groups": len(source_groups),
        "sample_overlap": 0,
        "source_group_overlap": 0,
        "collisions": group_report(groups),
    }, seconds


def choose_candidate(results: dict) -> tuple[str, dict[str, list]]:
    scores = {}
    for name, result in results.items():
        collisions = result["collisions"]
        coverage = result["combined_token_statistics"]["coverage_rate"]
        scores[name] = [
            collisions["ambiguity_floor"],
            collisions["distinct_token_set_mergers"],
            collisions["pairwise_cross_partition_groups"]["train__validation"],
            -(coverage if coverage is not None else 0),
            result["sparse_array_bytes"],
            result["strategy"]["paper_similarity_rank"],
            name,
        ]
    return min(scores, key=scores.__getitem__), scores
