"""Verify approved feature inputs, fit training-only, and persist sparse matrices."""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from scripts.split_dataset import ARCHIVE, PHASE01, ROOT, corpus_inputs
from src.data.eda import describe
from src.data.equivalence import Request
from src.data.loader import file_sha256
from src.data.splitter import canonical_json, verify_split
from src.features.bow import binary_indices, term_counts
from src.features.matrix_encoder import densify
from src.features.vocabulary import OOV_INDEX, POSITIONS, SHAPE, Vocabulary, fit_training
from src.preprocessing.token_audit import PARTITIONS

PREPROCESSING = ROOT / "artifacts/preprocessing"


@dataclass(frozen=True)
class FeatureInputs:
    directory: Path
    membership: dict[str, list[int]]
    verified: dict[int, Request]


def approved_inputs(config_path: Path, preprocessing: Path) -> tuple[FeatureInputs, dict]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    fixed = {
        "version": 1,
        "shape": list(SHAPE),
        "mapping": "row_major",
        "matrix_dtype": "uint8",
        "ranking": "descending_term_frequency_then_lexical",
        "oov_policy": "reserved_presence_at_zero",
    }
    if any(config[key] != value for key, value in fixed.items()):
        raise ValueError("Unsupported feature encoder configuration")
    if type(config["batch_size"]) is not int or config["batch_size"] < 1:
        raise ValueError("Invalid batch size")

    rows, source, phase01 = corpus_inputs()
    split_path = PHASE01 / "split_manifest.json"
    if (
        file_sha256(ARCHIVE) != source["input"]["sha256"]
        or file_sha256(split_path) != config["approved_split_sha256"]
    ):
        raise ValueError("Phase 01 archive or Phase 02 split has changed")
    split = json.loads(split_path.read_bytes())
    if split["corpus_sha256"] != phase01["source_representation"]["reconstructed_export_sha256"]:
        raise ValueError("Phase 02 corpus identity mismatch")
    integrity = json.loads((PHASE01 / "split_integrity_report.json").read_bytes())
    if verify_split(rows, split) != integrity:
        raise ValueError("Frozen membership or quarantine failed verification")

    check = PREPROCESSING / "checksums.sha256"
    if file_sha256(check) != config["approved_preprocessing_checksums_sha256"]:
        raise ValueError("Phase 03 checksum manifest changed")
    approved = {
        name: digest for digest, name in (line.split() for line in check.read_text().splitlines())
    }
    aggregates = {"statistics.json", "equivalence_report.json", "preprocessing_manifest.json"}
    if set(approved) != aggregates | {f"{p}.jsonl" for p in PARTITIONS}:
        raise ValueError("Incomplete Phase 03 checksums")
    for name, digest in approved.items():
        if file_sha256(preprocessing / name) != digest:
            raise ValueError(f"Phase 03 local checksum mismatch: {name}")
        if name in aggregates and file_sha256(PREPROCESSING / name) != digest:
            raise ValueError(f"Phase 03 published checksum mismatch: {name}")
    inputs = FeatureInputs(preprocessing, split["membership"], {row.sample_id: row for row in rows})
    for partition in PARTITIONS:
        for _ in records_for(inputs, partition):
            pass
    return inputs, config


def records_for(inputs: FeatureInputs, partition: str) -> Iterator[tuple[Request, dict]]:
    with (inputs.directory / f"{partition}.jsonl").open(encoding="utf-8") as stream:
        for sample, line in zip(inputs.membership[partition], stream, strict=True):
            record = json.loads(line)
            row = inputs.verified[sample]
            metadata = record["metadata"]
            if (
                metadata["sample_id"] != sample
                or metadata["partition"] != partition
                or metadata["source_group"] != row.source_group
                or metadata["label"] != row.label
                or metadata["request_sha256"] != row.keys[0]
                or record["status"] != "processed"
                or not isinstance(record["tokens"], list)
                or any(not isinstance(token, str) or not token for token in record["tokens"])
            ):
                raise ValueError(f"Invalid preprocessing record: {partition} sample {sample}")
            yield row, record


def write_json(path: Path, value: dict) -> None:
    path.write_bytes(canonical_json(value))


def encode_partition(
    inputs: FeatureInputs,
    partition: str,
    index: dict[str, int],
    excluded: set[str],
    output: Path,
    batch_size: int,
) -> tuple[dict, dict]:
    indptr, indices = [0], []
    active_counts = []
    terms: Counter[str] = Counter()
    token_lengths: dict[str, list[int]] = {"0": [], "1": []}
    totals: Counter[str] = Counter(
        dict.fromkeys(
            (
                "covered_occurrences",
                "oov_occurrences",
                "excluded_training_occurrences",
                "requests_with_oov",
                "without_known_features",
                "empty_encoded_matrices",
            ),
            0,
        )
    )
    info_path = output / f"{partition}_metadata.jsonl"
    with info_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row, record in records_for(inputs, partition):
            tokens = record["tokens"]
            terms.update(tokens)
            token_lengths[str(row.label)].append(len(tokens))
            counts = term_counts(tokens, index)
            active = binary_indices(counts)
            indices.extend(active)
            indptr.append(len(indices))
            unknown = counts[OOV_INDEX]
            excluded_count = sum(token in excluded for token in tokens)
            active_counts.append(len(active))
            totals["covered_occurrences"] += len(tokens) - unknown
            totals["oov_occurrences"] += unknown
            totals["excluded_training_occurrences"] += excluded_count
            totals["requests_with_oov"] += bool(unknown)
            totals["without_known_features"] += not any(active)
            totals["empty_encoded_matrices"] += not active
            metadata = {
                "sample_id": row.sample_id,
                "source_group": row.source_group,
                "label": row.label,
                "original_token_set": record["fingerprints"]["binary_set"],
                "original_multiset": record["fingerprints"]["multiset"],
                "oov_occurrences": unknown,
                "excluded_training_occurrences": excluded_count,
            }
            stream.write(json.dumps(metadata, sort_keys=True) + "\n")

    starts = np.asarray(indptr, dtype="<u4")
    flat = np.asarray(indices, dtype="<u2")
    path = output / f"{partition}_sparse.npz"
    np.savez_compressed(path, indptr=starts, indices=flat)
    rows = len(indptr) - 1
    n_tokens = terms.total()
    n_used = min(rows, batch_size)
    exemplar = densify(flat[starts[i] : starts[i + 1]] for i in range(n_used))
    float_exemplar = exemplar.astype(np.float32)
    coverage = {
        **totals,
        "requests": rows,
        "token_occurrences": n_tokens,
        "unique_tokens": len(terms),
        "unique_covered_tokens": sum(token in index for token in terms),
        "unique_oov_tokens": sum(token not in index for token in terms),
        "unseen_in_training_occurrences": (
            totals["oov_occurrences"] - totals["excluded_training_occurrences"]
        ),
        "oov_rate": totals["oov_occurrences"] / n_tokens if n_tokens else 0,
        "coverage_rate": totals["covered_occurrences"] / n_tokens if n_tokens else 0,
        "active_features": describe(active_counts) if rows else None,
        "mean_matrix_sparsity": 1 - len(indices) / (rows * POSITIONS) if rows else 1,
        "token_length_by_class": {k: describe(v) if v else None for k, v in token_lengths.items()},
    }
    storage = {
        "requests": rows,
        "active_positions": len(indices),
        "sparse_file": path.name,
        "sparse_sha256": file_sha256(path),
        "sparse_disk_bytes": path.stat().st_size,
        "sparse_array_bytes": starts.nbytes + flat.nbytes,
        "metadata_file": info_path.name,
        "metadata_sha256": file_sha256(info_path),
        "metadata_disk_bytes": info_path.stat().st_size,
        "measured_batch_rows": n_used,
        "measured_uint8_batch_bytes": exemplar.nbytes,
        "measured_float32_batch_bytes": float_exemplar.nbytes,
    }
    return coverage, storage


def build_features(inputs: FeatureInputs, config: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    vocabulary, training_terms, documents = fit_training(
        (record["tokens"] for _, record in records_for(inputs, "train")),
        max_known_tokens=config["max_known_tokens"],
        min_term_frequency=config["min_term_frequency"],
    )
    frozen_vocabulary = output / "vocabulary.json"
    vocabulary.save(frozen_vocabulary)
    settings = output / "encoder_config.json"
    write_json(settings, config)
    feature_metadata = {
        "vocabulary_sha256": file_sha256(frozen_vocabulary),
        "encoder_config_sha256": file_sha256(settings),
        "fitted_partition": "train",
        "training_documents": documents,
        "positions": POSITIONS,
        "oov_index": OOV_INDEX,
        "known_positions": len(vocabulary.entries),
        "unused_positions": POSITIONS - len(vocabulary.entries) - 1,
        "configuration": config,
    }
    # Publish both fingerprints before accessing any held-out feature statistics.
    write_json(output / "feature_metadata.json", feature_metadata)
    index = Vocabulary.load(frozen_vocabulary).index()
    excluded = set(training_terms) - index.keys()
    below_threshold = sum(
        frequency < config["min_term_frequency"] for frequency in training_terms.values()
    )
    occurrences = training_terms.total()
    covered = sum(entry.term_frequency for entry in vocabulary.entries)
    write_json(
        output / "vocabulary_statistics.json",
        {
            "training_unique_tokens": len(training_terms),
            "training_token_occurrences": occurrences,
            "known_tokens": len(index),
            "excluded_unique_tokens": len(excluded),
            "excluded_below_frequency_threshold": below_threshold,
            "excluded_by_capacity": len(excluded) - below_threshold,
            "excluded_occurrences": occurrences - covered,
            "training_frequency_coverage": covered / occurrences if occurrences else 0,
            "known_capacity_utilization": len(index) / (POSITIONS - 1),
            "included_term_frequency_histogram": dict(
                Counter(str(entry.term_frequency) for entry in vocabulary.entries)
            ),
        },
    )
    coverage, storage = {}, {}
    for part in PARTITIONS:
        coverage[part], storage[part] = encode_partition(
            inputs, part, index, excluded, output, config["batch_size"]
        )
    write_json(output / "coverage_report.json", coverage)
    write_json(
        output / "encoding_manifest.json",
        {
            "shape": list(SHAPE),
            "sparse_storage": "npz CSR-style indptr uint32 and indices uint16, implicit ones",
            "full_dense_positions": sum(part["requests"] for part in storage.values()) * POSITIONS,
            "partitions": storage,
        },
    )
