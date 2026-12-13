"""Audit exact equality of the final binary matrices and its causes."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.data.loader import file_sha256
from src.features.bow import binary_indices, term_counts
from src.features.dataset_pipeline import FeatureInputs, records_for
from src.features.matrix_encoder import densify
from src.features.vocabulary import OOV_INDEX, POSITIONS, Vocabulary
from src.preprocessing.token_audit import PARTITIONS, Group, summarize


def matrix_fingerprint(active: np.ndarray) -> str:
    """Hash the exact fixed-size binary matrix in row-major, little-bit order."""
    packed = np.zeros(POSITIONS // 8, dtype=np.uint8)
    np.bitwise_or.at(packed, active // 8, (1 << (active % 8)).astype(np.uint8))
    return hashlib.sha256(packed.tobytes()).hexdigest()


class EncodedAudit:
    def __init__(self) -> None:
        self.groups: dict[str, Group] = {}
        self.first_multisets: dict[tuple[str, str], str] = {}
        self.binary_collisions: set[str] = set()
        self.with_oov: set[str] = set()
        self.with_training_exclusion: set[str] = set()
        self.with_unseen: set[str] = set()

    def add(self, fingerprint: str, partition: str, metadata: dict) -> None:
        original = metadata["original_token_set"]
        multiset = metadata["original_multiset"]
        if fingerprint not in self.groups:
            self.groups[fingerprint] = Group(original)
        self.groups[fingerprint].add(partition, metadata["label"], original)
        previous = self.first_multisets.setdefault((fingerprint, original), multiset)
        if previous != multiset:
            self.binary_collisions.add(fingerprint)
        oov = metadata["oov_occurrences"]
        excluded = metadata["excluded_training_occurrences"]
        if oov:
            self.with_oov.add(fingerprint)
        if excluded:
            self.with_training_exclusion.add(fingerprint)
        if oov > excluded:
            self.with_unseen.add(fingerprint)

    def report(self) -> dict:
        merged = {key: group for key, group in self.groups.items() if group.merges_phase02_keys}
        if merged.keys() - self.with_oov:
            raise ValueError("Distinct raw sets merged without OOV projection")
        all_stats = summarize(self.groups)
        new_stats = summarize(merged)
        return {
            "matrix_identity": all_stats,
            "new_equality_after_vocabulary_projection": new_stats,
            "groups_with_binary_aggregation_of_distinct_multisets": len(self.binary_collisions),
            "projected_groups_with_training_exclusions": len(
                merged.keys() & self.with_training_exclusion
            ),
            "projected_groups_with_unseen_tokens": len(merged.keys() & self.with_unseen),
            "empty_matrix_requests": sum(
                sum(labels.values())
                for labels in self.groups.get(
                    matrix_fingerprint(np.array([], dtype=np.uint16)), Group("")
                ).members.values()
            ),
        }


def read_sparse(path: Path, expected_rows: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        offsets = archive["indptr"]
        active = archive["indices"]
    if (
        offsets.dtype != np.dtype("<u4")
        or active.dtype != np.dtype("<u2")
        or offsets.shape != (expected_rows + 1,)
        or active.ndim != 1
        or offsets[0] != 0
        or offsets[-1] != len(active)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError(f"Invalid sparse archive: {path.name}")
    return offsets, active


def audit_features(inputs: FeatureInputs, config: dict, directory: Path) -> dict:
    manifest = json.loads((directory / "encoding_manifest.json").read_bytes())
    frozen = json.loads((directory / "feature_metadata.json").read_bytes())
    vocabulary = directory / "vocabulary.json"
    settings = directory / "encoder_config.json"
    if (
        frozen["configuration"] != config
        or json.loads(settings.read_bytes()) != config
        or file_sha256(settings) != frozen["encoder_config_sha256"]
        or file_sha256(vocabulary) != frozen["vocabulary_sha256"]
        or manifest["shape"] != config["shape"]
    ):
        raise ValueError("Frozen encoder files or configuration changed")
    index = Vocabulary.load(vocabulary).index()
    audit = EncodedAudit()
    seen: set[int] = set()
    seen_groups: dict[str, str] = {}
    actual_counts: Counter[str] = Counter()

    for partition in PARTITIONS:
        details = manifest["partitions"][partition]
        count = len(inputs.membership[partition])
        sparse, metadata = (directory / details[name] for name in ("sparse_file", "metadata_file"))
        if (
            details["requests"] != count
            or file_sha256(sparse) != details["sparse_sha256"]
            or file_sha256(metadata) != details["metadata_sha256"]
        ):
            raise ValueError(f"Changed encoded inputs for {partition}")
        offsets, flat = read_sparse(sparse, count)
        with metadata.open(encoding="utf-8") as stream:
            for position, ((row, source), line) in enumerate(
                zip(records_for(inputs, partition), stream, strict=True)
            ):
                stored = json.loads(line)
                active = flat[offsets[position] : offsets[position + 1]]
                counts = term_counts(source["tokens"], index)
                if (
                    stored["sample_id"] != row.sample_id
                    or row.sample_id in seen
                    or stored["source_group"] != row.source_group
                    or stored["label"] != row.label
                    or stored["original_token_set"] != source["fingerprints"]["binary_set"]
                    or stored["original_multiset"] != source["fingerprints"]["multiset"]
                    or stored["oov_occurrences"] != counts[OOV_INDEX]
                    or not 0 <= stored["excluded_training_occurrences"] <= counts[OOV_INDEX]
                    or tuple(active) != binary_indices(counts)
                    or seen_groups.setdefault(row.source_group, partition) != partition
                ):
                    raise ValueError(
                        f"Encoded row verification failed: {partition} #{row.sample_id}"
                    )
                digest = matrix_fingerprint(active)
                if position == 0:
                    matrix = densify((active,))[0]
                    equivalent = hashlib.sha256(
                        np.packbits(matrix.ravel(), bitorder="little").tobytes()
                    ).hexdigest()
                    if equivalent != digest:
                        raise ValueError("Sparse and dense binary fingerprints differ")
                audit.add(digest, partition, stored)
                seen.add(row.sample_id)
                actual_counts[partition] += 1
    if seen != set(inputs.verified):
        raise ValueError("Encoded artifact coverage differs from verified corpus")
    return {
        **audit.report(),
        "unique_sample_ids": len(seen),
        "unique_source_groups": len(seen_groups),
        "sample_overlap": 0,
        "source_group_overlap": 0,
        "verified_counts": dict(actual_counts),
        "fingerprint": "SHA-256 of exact row-major 34000-bit matrix, little bit order",
    }
