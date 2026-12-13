"""Run one real matched smoke epoch on each encoder track."""

import argparse
import gc
from pathlib import Path

import numpy as np
from tensorflow import keras

from scripts.build_model import CNN_CONFIG
from src.features.dataset_pipeline import PREPROCESSING, write_json
from src.models.configuration import load_cnn_configuration
from src.models.resources import host_information
from src.training.batch_loader import (
    BatchLoader,
    balanced_subset,
    load_development_partition,
    verify_feature_seals,
)
from src.training.smoke import smoke_track


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CNN_CONFIG)
    parser.add_argument("--preprocessed", type=Path, default=PREPROCESSING / "local/run-a")
    parser.add_argument("--output", type=Path, required=True, help="Fresh ignored output directory")
    args = parser.parse_args()
    config = load_cnn_configuration(args.config)
    split = verify_feature_seals(args.preprocessed)
    args.output.mkdir(parents=True, exist_ok=False)
    tracks = {}
    reference = {}
    for track in ("A", "D"):
        loaders = []
        for partition, per_class in (("train", 20), ("validation", 4)):
            data = load_development_partition(track, partition, split, args.preprocessed)
            selected = balanced_subset(data, per_class, config.seed)
            identifiers = data.sample_ids[selected]
            if track == "A":
                reference[partition] = identifiers
            elif not np.array_equal(identifiers, reference[partition]):
                raise ValueError("Smoke tracks selected different sample ordinals")
            loaders.append(
                BatchLoader(
                    data,
                    config.batch_size,
                    seed=config.seed,
                    shuffle=partition == "train",
                    rows=selected,
                )
            )
        result = smoke_track(config, *loaders, args.output / f"smoke_{track}.keras")
        train_count = len(split["membership"]["train"])
        validation_count = len(split["membership"]["validation"])
        estimate = (
            sum(result["training_step_seconds"]) / result["training_requests"] * train_count
            + result["validation_seconds"] / result["validation_requests"] * validation_count
        )
        result["linear_full_epoch_estimate_seconds"] = estimate
        result["linear_200_epoch_estimate_hours"] = estimate * 200 / 3600
        result["linear_400_epoch_estimate_hours"] = estimate * 400 / 3600
        tracks[track] = result
        print("Smoke", track, "finished", result["optimizer_steps"], "optimizer steps")
        keras.backend.clear_session()
        gc.collect()
    for field in (
        "initial_weights_sha256",
        "training_sample_order_sha256",
        "validation_sample_order_sha256",
    ):
        if tracks["A"][field] != tracks["D"][field]:
            raise ValueError(f"Unmatched smoke comparison: {field}")
    write_json(
        args.output / "smoke_training_report.json",
        {
            "host": host_information(),
            "cnn_configuration_sha256": config.fingerprint,
            "partitions_used_for_model": ["train", "validation"],
            "test_prediction_count": 0,
            "approved_partition_sizes": {p: len(ids) for p, ids in split["membership"].items()},
            "matching_initialization_and_samples": True,
            "tracks": tracks,
            "estimate_scope": "Per-request extrapolation; excludes logging and checkpoint I/O",
        },
    )


if __name__ == "__main__":
    main()
