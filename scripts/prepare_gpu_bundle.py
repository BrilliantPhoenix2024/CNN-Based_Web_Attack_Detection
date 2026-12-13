"""Assemble the frozen development-only GPU bundle locally."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.data.loader import file_sha256
from src.features.oov_protocol import FEATURE_ROOT, SPLIT_SHA256
from src.training.batch_loader import DEVELOPMENT, load_development_partition, verify_feature_seals
from src.training.portable_data import COUNTS, KIND, MODEL_SHA256, TRACKS
from src.training.transfer import pack

ROOT = Path(__file__).resolve().parents[1]
SPARSE = {"A": "run-a", "D": "oov-independent"}


def prepare(destination: Path) -> str:
    preprocessed = ROOT / "artifacts/preprocessing/local/run-a"
    split = verify_feature_seals(preprocessed)
    files = {path.relative_to(ROOT).as_posix(): path for path in (ROOT / "src").rglob("*.py")}
    for name in (
        "scripts/split_dataset.py",
        "scripts/train_portable.py",
        "scripts/transfer_training_results.py",
        "requirements-gpu.txt",
        "configs/cnn.yaml",
        "configs/experiment_a_400.yaml",
        "configs/experiment_d_400.yaml",
    ):
        files[name] = ROOT / name
    decision = json.loads((FEATURE_ROOT / "remediation/selection_decision.json").read_bytes())
    with TemporaryDirectory() as temp:
        for partition in DEVELOPMENT:
            baseline, selected = [
                load_development_partition(track, partition, split, preprocessed)
                for track in TRACKS
            ]
            if (
                not np.array_equal(baseline.sample_ids, selected.sample_ids)
                or not np.array_equal(baseline.labels, selected.labels)
                or len(baseline.labels) != COUNTS[partition]
            ):
                raise ValueError(f"Frozen tracks disagree on {partition} rows")
            labels = Path(temp) / f"{partition}_labels.npz"
            np.savez_compressed(labels, labels=baseline.labels.astype(np.uint8))
            files[f"development/{labels.name}"] = labels
            for track in TRACKS:
                name = f"{partition}_sparse.npz"
                files[f"development/{track}/{name}"] = FEATURE_ROOT / "local" / SPARSE[track] / name
        return pack(
            destination,
            files,
            {
                "kind": KIND,
                "counts": COUNTS,
                "split_sha256": SPLIT_SHA256,
                "model_sha256": MODEL_SHA256,
                "encoder_sha256": {
                    "A": file_sha256(FEATURE_ROOT / "feature_metadata.json"),
                    "D": decision["selected_encoder_sha256"],
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    print(prepare(parser.parse_args().destination))
