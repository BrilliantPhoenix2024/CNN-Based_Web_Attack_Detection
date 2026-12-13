"""Integrity checks, data boundary and serialization for Phase 04B."""

import json
from dataclasses import asdict
from pathlib import Path

import yaml

from scripts.split_dataset import ARCHIVE, CORPUS, PHASE01, ROOT
from src.data.loader import file_sha256
from src.features.collision_analysis import Observation
from src.features.dataset_pipeline import PREPROCESSING, write_json
from src.features.oov_encoder import OOVEncoder, Strategy
from src.features.vocabulary import POSITIONS, SHAPE, Vocabulary

FEATURE_ROOT = ROOT / "artifacts/features"
EXPERIMENT = ROOT / "configs/oov_experiments.yaml"
ORIGINAL = FEATURE_ROOT / "local/run-a"
DEVELOPMENT = ("train", "validation")
ORIGINAL_CHECKSUMS = "2ebf84de512bc0fb1e5968abeaf7985ea329c9151e0ce94bee4356e84f62116c"
SPLIT_SHA256 = "cf6edb402766b0265f0dab820e004f17340cb21410dcd5c30c5b40f16c7e65f1"
PREPROCESSING_SHA256 = "fea43d1651590d47a40a7f4fc10c3e9091eab3c885a7e2145d6d20ff0276b237"
ORDER = (
    "development_ambiguity_floor",
    "distinct_token_set_mergers",
    "train_validation_collision_groups",
    "descending_development_occurrence_coverage",
    "sparse_array_bytes",
    "paper_similarity_rank",
    "candidate_id",
)


def verify_inputs(preprocessed: Path) -> dict:
    src = json.loads((PHASE01 / "dataset_manifest.json").read_bytes())
    original_input = json.loads((PHASE01 / "validation_report.json").read_bytes())
    corpus = original_input["source_representation"]["reconstructed_export_sha256"]
    split_path = PHASE01 / "split_manifest.json"
    if (
        file_sha256(ARCHIVE) != src["input"]["sha256"]
        or file_sha256(CORPUS) != corpus
        or file_sha256(split_path) != SPLIT_SHA256
    ):
        raise ValueError("Approved archive, reconstructed corpus, or frozen split changed")
    split = json.loads(split_path.read_bytes())
    if split["corpus_sha256"] != corpus:
        raise ValueError("Frozen split refers to a different corpus")
    check = PREPROCESSING / "checksums.sha256"
    if file_sha256(check) != PREPROCESSING_SHA256:
        raise ValueError("Phase 03 checksums changed")
    for line in check.read_text().splitlines():
        digest, name = line.split()
        if file_sha256(preprocessed / name) != digest:
            raise ValueError(f"Local Phase 03 artifact changed: {name}")
        if name.endswith(".json") and file_sha256(PREPROCESSING / name) != digest:
            raise ValueError(f"Published Phase 03 artifact changed: {name}")

    original_check = FEATURE_ROOT / "checksums.sha256"
    if file_sha256(original_check) != ORIGINAL_CHECKSUMS:
        raise ValueError("Candidate A baseline manifest changed")
    for line in original_check.read_text().splitlines():
        digest, name = line.split()
        if file_sha256(ORIGINAL / name) != digest:
            raise ValueError(f"Candidate A local baseline file changed: {name}")
        public = FEATURE_ROOT / name
        if public.is_file() and file_sha256(public) != digest:
            raise ValueError(f"Candidate A published artifact changed: {name}")
    return split


def load_config(path: Path) -> tuple[dict, dict[str, Strategy]]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        config["version"] != 1
        or config["positions"] != POSITIONS
        or config["shape"] != list(SHAPE)
        or config["hash_algorithm"] != "blake2b_64_keyed"
        or tuple(config["selection_order"]) != ORDER
        or config["hash_seed"] != 42
        or config["min_term_frequency"] != 1
    ):
        raise ValueError("Invalid preregistered OOV protocol")
    expected = {
        "A": Strategy("bucket", 1, 33999, 0),
        "B": Strategy("drop", 0, 33999, 1),
        **{f"C{n}": Strategy("bucket", n, POSITIONS - n, 2) for n in (16, 64, 256, 1024)},
        "D": Strategy("full_hash", POSITIONS, 0, 3),
    }
    strategies = {name: Strategy(**value) for name, value in config["candidates"].items()}
    if strategies != expected:
        raise ValueError("Candidate configurations differ from the preregistered protocol")
    return config, strategies


def observation(record: dict) -> Observation:
    metadata = record["metadata"]
    if (
        record["status"] != "processed"
        or type(metadata["label"]) is not int
        or metadata["label"] not in (0, 1)
        or not metadata["source_group"]
        or not isinstance(record["tokens"], list)
        or any(not isinstance(token, str) or not token for token in record["tokens"])
    ):
        raise ValueError("Invalid approved preprocessing record")
    return Observation(
        metadata["sample_id"],
        metadata["source_group"],
        metadata["label"],
        tuple(record["tokens"]),
        record["fingerprints"]["binary_set"],
    )


def development_rows(path: Path, membership: dict[str, list[int]]) -> dict[str, list[Observation]]:
    records = {}
    for partition in DEVELOPMENT:
        requests = []
        with (path / f"{partition}.jsonl").open(encoding="utf-8") as stream:
            for sample, line in zip(membership[partition], stream, strict=True):
                record = json.loads(line)
                row = observation(record)
                if row.sample_id != sample or record["metadata"]["partition"] != partition:
                    raise ValueError("Development membership mismatch")
                requests.append(row)
        records[partition] = requests
    return records


def freeze(
    directory: Path,
    name: str,
    strategy: Strategy,
    seed: int,
    vocabulary: Vocabulary | None,
    experiment: Path,
    scores: dict,
) -> None:
    vocabulary_sha = None
    if vocabulary is not None:
        path = directory / "selected_vocabulary.json"
        vocabulary.save(path)
        vocabulary_sha = file_sha256(path)
    config_path = directory / "selected_encoder.json"
    write_json(
        config_path,
        {
            "candidate": name,
            "strategy": asdict(strategy),
            "hash_algorithm": "blake2b_64_keyed",
            "hash_seed": seed,
            "shape": list(SHAPE),
            "mapping": "row_major",
            "binary": True,
            "reserved_positions": list(range(strategy.buckets))
            if strategy.mode == "bucket"
            else [],
            "hashed_range": [0, strategy.buckets] if strategy.buckets else None,
            "known_start": max(1, strategy.buckets) if vocabulary is not None else None,
            "vocabulary_sha256": vocabulary_sha,
        },
    )
    write_json(
        directory / "selection_decision.json",
        {
            "candidate": name,
            "selection_order": list(ORDER),
            "scores_in_priority_order": scores,
            "fit_partitions": ["train"] if vocabulary is not None else [],
            "development_partitions": list(DEVELOPMENT),
            "development_sha256": file_sha256(directory / "development_results.json"),
            "experiment_sha256": file_sha256(experiment),
            "split_sha256": SPLIT_SHA256,
            "original_baseline_sha256": ORIGINAL_CHECKSUMS,
            "selected_encoder_sha256": file_sha256(config_path),
            "selected_vocabulary_sha256": vocabulary_sha,
        },
    )


def load_frozen(directory: Path, experiment: Path) -> tuple[OOVEncoder, dict]:
    config, strategies = load_config(experiment)
    decision = json.loads((directory / "selection_decision.json").read_bytes())
    encoder_path = directory / "selected_encoder.json"
    if (
        file_sha256(encoder_path) != decision["selected_encoder_sha256"]
        or file_sha256(directory / "development_results.json") != decision["development_sha256"]
        or file_sha256(experiment) != decision["experiment_sha256"]
        or decision["split_sha256"] != SPLIT_SHA256
        or decision["original_baseline_sha256"] != ORIGINAL_CHECKSUMS
    ):
        raise ValueError("Selected encoder seal does not match the frozen artifacts")
    frozen = json.loads(encoder_path.read_bytes())
    strategy = strategies[decision["candidate"]]
    if (
        frozen["candidate"] != decision["candidate"]
        or frozen["strategy"] != asdict(strategy)
        or frozen["hash_seed"] != config["hash_seed"]
        or frozen["hash_algorithm"] != config["hash_algorithm"]
        or frozen["shape"] != list(SHAPE)
        or not frozen["binary"]
        or frozen["mapping"] != "row_major"
        or frozen["vocabulary_sha256"] != decision["selected_vocabulary_sha256"]
    ):
        raise ValueError("Selected encoder configuration changed")
    vocabulary = None
    if frozen["vocabulary_sha256"] is not None:
        path = directory / "selected_vocabulary.json"
        if file_sha256(path) != frozen["vocabulary_sha256"]:
            raise ValueError("Selected vocabulary checksum mismatch")
        vocabulary = Vocabulary.load(path)
    return OOVEncoder(strategy, frozen["hash_seed"], vocabulary), decision
