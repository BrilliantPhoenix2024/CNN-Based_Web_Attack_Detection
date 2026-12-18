"""Run frozen CPU inference or benchmark development rows without opening the test partition."""

import argparse
import hashlib
import json
import os
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data.loader import file_sha256
from src.features.dataset_pipeline import PREPROCESSING
from src.features.equivalence import read_sparse
from src.features.oov_protocol import FEATURE_ROOT, SPLIT_SHA256
from src.features.vocabulary import POSITIONS, SHAPE
from src.training.batch_loader import BatchLoader
from src.training.portable_data import MODEL_SHA256, load_partition, verify_development

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "artifacts/models/phase06c/final_checkpoint_selection.json"
SPLIT = ROOT / "artifacts/data/split_manifest.json"
PREPROCESSED = PREPROCESSING / "local/run-a"
BUNDLE = ROOT / "artifacts/models/local/phase06c-verified-bundle"
PREFLIGHT = ROOT / "artifacts/models/local/phase07-preflight"
OUTPUT = ROOT / "artifacts/evaluation/local/phase07"
COUNTS = {"train": 34728, "validation": 5789, "test": 17364, "quarantine": 3184}
TEST_COUNTS = {"0": 9892, "1": 7472}
THRESHOLD = 0.5
BATCH_SIZE = 32
BASELINE = "72d9cb54d884a72ce2190d3367c75c821a1224ce"
ROLES = {"A": (200, 102, 400, 102), "D": (200, 17, 400, 17)}
ROLE_NAMES = ("200_fixed_epoch", "200_best_validation", "400_fixed_epoch", "400_best_validation")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def resolve(selection, root=ROOT):
    require(selection["classification_threshold"] == THRESHOLD, "Threshold changed")
    require(
        selection["selection_rule"] == "Earliest maximum validation accuracy within each budget",
        "Selection rule changed",
    )
    require(set(selection["tracks"]) == set(ROLES), "Unexpected tracks")
    unique, roles = {}, {}
    for track, epochs in ROLES.items():
        track_roles = selection["tracks"][track]
        require(set(track_roles) == set(ROLE_NAMES), "Unexpected role names")
        for role, epoch in zip(ROLE_NAMES, epochs, strict=True):
            checkpoint = track_roles[role]
            key = f"{track}-{epoch}"
            base = "artifacts/models/local/phase06c/segment-400"
            path = f"{base}/CNN-{track}-400/epoch-{epoch:03d}.keras"
            require(
                checkpoint["path"] == path
                and checkpoint["epoch"] == epoch
                and checkpoint["optimizer_iterations"] == epoch * 1086,
                "Invalid frozen checkpoint role",
            )
            if key not in unique:
                require(
                    file_sha256(root / path) == checkpoint["sha256"], "Checkpoint hash mismatch"
                )
                unique[key] = checkpoint
            require(unique[key] == checkpoint, "Alias metadata mismatch")
            roles[f"{track}_{role}"] = key
    return unique, roles


def preflight():
    selection = read(SELECTION)
    unique, roles = resolve(selection)
    lineage = verify_development(BUNDLE)["metadata"]
    require(
        lineage == selection["input_lineage"]
        and lineage["model_sha256"] == MODEL_SHA256
        and lineage["split_sha256"] == SPLIT_SHA256 == file_sha256(SPLIT),
        "Development, model or split seal mismatch",
    )
    integrity = read(ROOT / "artifacts/data/split_integrity_report.json")
    require(
        integrity["split_sizes"] == COUNTS
        and integrity["sample_overlap"] == 0
        and integrity["class_counts"]["test"] == TEST_COUNTS
        and not any(integrity["group_overlap"].values()),
        "Frozen partition audit differs",
    )
    for filename in ("segment_400_audit.json", SELECTION.name):
        require(
            file_sha256(PREFLIGHT / filename)
            == file_sha256(ROOT / "artifacts/models/phase06c" / filename),
            "Final Phase 06C reproduction differs",
        )
    split = read(SPLIT)
    validation = read(ROOT / "artifacts/data/validation_report.json")
    require(
        split["corpus_sha256"]
        == validation["source_representation"]["reconstructed_export_sha256"],
        "Frozen split corpus fingerprint differs from the authoritative validation report",
    )
    membership = split["membership"]
    ids = [sample for rows in membership.values() for sample in rows]
    require(
        {k: len(v) for k, v in membership.items()} == COUNTS and len(set(ids)) == len(ids) == 61065,
        "Partition membership differs",
    )
    return split, unique, roles


@dataclass(frozen=True)
class HeldOutRows:
    offsets: np.ndarray
    positions: np.ndarray
    sample_ids: np.ndarray
    labels: np.ndarray
    partition: str = "test"

    def __post_init__(self):
        count = len(self.sample_ids)
        require(self.partition == "test", "Only the independent partition is accepted")
        require(
            len(np.unique(self.sample_ids)) == count
            and self.labels.shape == (count,)
            and np.isin(self.labels, [0, 1]).all()
            and self.offsets.shape == (count + 1,)
            and self.offsets[0] == 0
            and self.offsets[-1] == len(self.positions)
            and np.all(self.offsets[1:] >= self.offsets[:-1])
            and np.all(self.positions < POSITIONS),
            "Invalid sparse or label alignment",
        )
        for low, high in zip(self.offsets[:-1], self.offsets[1:], strict=True):
            row = self.positions[low:high]
            require(not np.any(row[1:] <= row[:-1]), "Unsorted or duplicate sparse indices")


def load_test(split, track):
    from src.features.oov_protocol import EXPERIMENT
    from src.training.batch_loader import load_frozen

    members = split["membership"]["test"]
    baseline = read(FEATURE_ROOT / "encoding_manifest.json")["partitions"]["test"]
    remediation = FEATURE_ROOT / "remediation"
    audit = read(remediation / "independent_audit.json")
    _, decision = load_frozen(remediation, EXPERIMENT)
    lineage = read(SELECTION)["input_lineage"]
    require(
        file_sha256(FEATURE_ROOT / "feature_metadata.json") == lineage["encoder_sha256"]["A"]
        and audit["selected_encoder_sha256"]
        == decision["selected_encoder_sha256"]
        == lineage["encoder_sha256"]["D"]
        and audit["split_sha256"] == SPLIT_SHA256,
        "Frozen encoder lineage differs",
    )
    for checks in (FEATURE_ROOT / "checksums.sha256", remediation / "checksums.sha256"):
        for line in checks.read_text().splitlines():
            digest, name = line.split()
            artifact = checks.parent / name
            if artifact.is_file():
                require(file_sha256(artifact) == digest, f"Feature seal differs: {name}")
    preprocessing = PREPROCESSING / "checksums.sha256"
    from src.features.oov_protocol import PREPROCESSING_SHA256

    require(file_sha256(preprocessing) == PREPROCESSING_SHA256, "Preprocessing seal differs")
    input_path = PREPROCESSED / "test.jsonl"
    expected = {
        name: h for h, name in (line.split() for line in preprocessing.read_text().splitlines())
    }
    require(
        file_sha256(input_path) == expected[input_path.name], "Test label and order seal differs"
    )
    labels, source_groups = [], set()
    with input_path.open(encoding="utf-8") as stream:
        for sample, line in zip(members, stream, strict=True):
            record = json.loads(line)
            meta = record["metadata"]
            require(
                record["status"] == "processed"
                and meta["partition"] == "test"
                and meta["sample_id"] == sample
                and meta["label"] in (0, 1)
                and meta["source_group"] not in source_groups,
                "Frozen test row differs",
            )
            source_groups.add(meta["source_group"])
            labels.append(meta["label"])
    require({str(k): labels.count(k) for k in (0, 1)} == TEST_COUNTS, "Class support differs")
    if track == "A":
        directory = FEATURE_ROOT / "local/run-a"
        sparse = directory / baseline["sparse_file"]
        expected_hash = baseline["sparse_sha256"]
        ordered = directory / baseline["metadata_file"]
        require(file_sha256(ordered) == baseline["metadata_sha256"], "A metadata seal differs")
        with ordered.open(encoding="utf-8") as stream:
            for sample, label, line in zip(members, labels, stream, strict=True):
                item = json.loads(line)
                require(
                    item["sample_id"] == sample and item["label"] == label,
                    "A sparse alignment differs",
                )
    elif track == "D":
        selected = audit["selected"]["partitions"]["test"]
        sparse = FEATURE_ROOT / "local/oov-independent" / selected["file"]
        expected_hash = selected["sha256"]
    else:
        raise ValueError("Unknown frozen encoder")
    require(file_sha256(sparse) == expected_hash, "Held-out sparse feature seal differs")
    offsets, positions = read_sparse(sparse, len(members))
    return HeldOutRows(offsets, positions, np.array(members), np.array(labels)), expected_hash


def checked_predictions(batches, runner, expected_ids, expected_labels):
    ids, labels, probabilities = [], [], []
    for index in range(len(batches)):
        dense, y = batches[index]
        rows = batches.batch_rows(index)
        p = np.asarray(runner(dense))
        require(
            p.shape == (len(rows), 1) and np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)),
            "Invalid probability batch",
        )
        ids.extend(batches.data.sample_ids[rows])
        labels.extend(y[:, 0])
        probabilities.extend(p[:, 0])
    require(
        np.array_equal(ids, expected_ids) and np.array_equal(labels, expected_labels),
        "Incomplete, reordered or misaligned predictions",
    )
    return np.asarray(probabilities, dtype=np.float64)


def predict_read_only(model, batches, predict, ids, labels):
    from src.training.smoke import tensor_fingerprint

    before = tensor_fingerprint(model.get_weights())
    scores = checked_predictions(batches, predict, ids, labels)
    require(tensor_fingerprint(model.get_weights()) == before, "Model state changed")
    return scores, before


def model_runner(checkpoint):
    import tensorflow as tf

    from src.models.configuration import load_cnn_configuration
    from src.models.model_factory import load_model

    require(not tf.config.list_logical_devices("GPU"), "Inference must use the CPU")
    model = load_model(ROOT / checkpoint["path"], compile_model=False)
    config = load_cnn_configuration(ROOT / "configs/cnn.yaml")
    require(
        config.fingerprint == MODEL_SHA256
        and model.count_params() == 8620545
        and model.layers[-1].activation == tf.keras.activations.sigmoid
        and not getattr(model, "optimizer", None),
        "Unexpected evaluation model",
    )

    @tf.function(input_signature=[tf.TensorSpec((None, *SHAPE), tf.float32)])
    def predict(batch):
        return model(batch, training=False)

    return model, predict


def benchmark():
    from src.models.resources import process_memory

    checkpoints, _ = resolve(read(SELECTION))
    development = load_partition(BUNDLE, "A", "validation")
    batches = BatchLoader(development, BATCH_SIZE, seed=42, rows=np.arange(384))
    _, predict = model_runner(checkpoints["A-400"])
    predict(batches[0][0]).numpy()
    start = perf_counter()
    checked_predictions(batches, predict, development.sample_ids[:384], development.labels[:384])
    seconds = perf_counter() - start
    return {
        "rows": 384,
        "batch_size": BATCH_SIZE,
        "seconds": seconds,
        "projected_six_run_seconds": seconds * COUNTS["test"] * 6 / 384,
        **process_memory(),
    }


def density_summary(data, track):
    known = set()
    for part in ("train", "validation"):
        dev = load_partition(BUNDLE, track, part)
        known.update(
            dev.positions[a:b].tobytes()
            for a, b in zip(dev.offsets[:-1], dev.offsets[1:], strict=False)
        )
    overlap = np.array(
        [
            data.positions[a:b].tobytes() in known
            for a, b in zip(data.offsets[:-1], data.offsets[1:], strict=False)
        ]
    )
    return np.diff(data.offsets), overlap


def run(output, benchmark_report):
    import tensorflow as tf

    from src.models.resources import process_memory

    split, checkpoints, roles = preflight()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "baseline": BASELINE,
        "threshold": THRESHOLD,
        "rule": "score > 0.5",
        "positive_label": 1,
        "batch_size": BATCH_SIZE,
        "partition": "test",
        "partition_counts": COUNTS,
        "class_support": TEST_COUNTS,
        "lineage": read(SELECTION)["input_lineage"],
        "reconstructed_corpus_sha256": split["corpus_sha256"],
        "dataset_manifest_sha256": file_sha256(ROOT / "artifacts/data/dataset_manifest.json"),
        "split_sha256": file_sha256(SPLIT),
        "selection_manifest_sha256": file_sha256(SELECTION),
        "roles": roles,
        "benchmark": benchmark_report,
        "device": "CPU",
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("tensorflow", "keras", "numpy", "scikit-learn")},
        "unique": {},
    }
    for track in ROLES:
        data, sparse_sha = load_test(split, track)
        batches = BatchLoader(data, BATCH_SIZE, seed=42)
        density, overlap = density_summary(data, track)
        for key, checkpoint in checkpoints.items():
            if not key.startswith(track + "-"):
                continue
            path = output / f"{key}.npz"
            require(not path.exists(), "Use a fresh output directory for a new inference run")
            tf.keras.backend.clear_session()
            model, predict = model_runner(checkpoint)
            start = perf_counter()
            scores, before = predict_read_only(
                model, batches, predict, data.sample_ids, data.labels
            )
            elapsed = perf_counter() - start
            np.savez_compressed(
                path,
                ids=data.sample_ids,
                labels=data.labels,
                scores=scores,
                density=density,
                overlap=overlap,
            )
            metadata["unique"][key] = {
                **checkpoint,
                "prediction_file": path.name,
                "prediction_sha256": file_sha256(path),
                "rows": len(scores),
                "sparse_sha256": sparse_sha,
                "inference_seconds": elapsed,
                "weights_sha256_before_after": before,
                **process_memory(),
            }
            print(f"{key} verified {len(scores)} predictions in {elapsed:.2f} s", flush=True)
    metadata["frozen_ids_sha256"] = hashlib.sha256(
        np.asarray(split["membership"]["test"], dtype="<i8").tobytes()
    ).hexdigest()
    write(output / "inference_manifest.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--approved-held-out", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    require(args.benchmark != args.approved_held_out, "Select exactly one execution mode")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if args.benchmark:
        args.output.mkdir(parents=True, exist_ok=True)
        measured = benchmark()
        write(args.output / "development_benchmark.json", measured)
        print(measured)
    else:
        run(args.output, read(args.output / "development_benchmark.json"))
