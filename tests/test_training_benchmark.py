import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.benchmark_training import CONFIG, comparison_rows, estimates
from src.features.dataset_pipeline import write_json
from src.training.batch_loader import BatchLoader, SparsePartition
from src.training.benchmark import (
    development_order,
    epoch_steps,
    load_benchmark_config,
    project_training,
    sample_loaders,
    stable_timing,
    timing_stats,
    vectorized_batch,
)
from src.training.benchmark_hardware import available_ram, cpu_inventory


def data(partition, count=2600):
    return SparsePartition(
        partition,
        np.arange(count + 1, dtype=np.uint32),
        np.arange(count, dtype=np.uint16),
        np.arange(10000, 10000 + count, dtype=np.int64),
        (np.arange(count) % 2).astype(np.float32),
    )


def test_configuration_rejects_unbounded_or_unplanned_values(tmp_path):
    actual = load_benchmark_config(CONFIG)
    assert actual["batch_sizes"] == [16, 32, 64, 128]
    actual["measured_train_updates"] = 400
    changed = tmp_path / "benchmark.yaml"
    changed.write_text(yaml.safe_dump(actual), encoding="utf-8")
    with pytest.raises(ValueError, match="bounded"):
        load_benchmark_config(changed)


def test_matched_development_subset_and_tail():
    config = load_benchmark_config(CONFIG)
    train, val = data("train"), data("validation")
    original = sample_loaders(train, val, config, 32)
    repeated = sample_loaders(train, val, config, 32)
    for name, (loader, warm, measured) in original.items():
        assert loader.data.partition in {"train", "validation"}
        np.testing.assert_array_equal(loader.order, repeated[name][0].order)
        assert len(loader) == warm + measured
    assert original["train_tail"][0][0][0].shape == (8, 200, 170, 1)
    assert original["validation_tail"][0][0][0].shape == (29, 200, 170, 1)
    with pytest.raises(ValueError, match="training and validation only"):
        data("test")
    assert development_order(train, 32, 42).tolist() == development_order(train, 32, 42).tolist()


def test_vectorized_probe_preserves_binary_features_and_label_alignment():
    source = SparsePartition(
        "train",
        np.array([0, 0, 3, 5], dtype=np.uint32),
        np.array([0, 170, 33999, 12, 453], dtype=np.uint16),
        np.array([10, 11, 12]),
        np.array([0, 1, 0], dtype=np.float32),
    )
    track_a = BatchLoader(source, 2, seed=42, rows=np.array([2, 0, 1]))
    track_d = BatchLoader(source, 2, seed=42, rows=np.array([2, 0, 1]))
    for loader in (track_a, track_d):
        for index in range(len(loader)):
            original, labels = loader[index]
            measured, same_labels = vectorized_batch(loader, index)
            np.testing.assert_array_equal(original, measured)
            np.testing.assert_array_equal(labels, same_labels)
    assert vectorized_batch(track_d, 0)[1][:, 0].tolist() == [0, 0]


def test_timing_statistics_and_stability():
    config = load_benchmark_config(CONFIG)
    stable = timing_stats([1.0, 1.01, 0.99] * 4)
    shifted = timing_stats([1.0] * 6 + [2.0] * 6)
    assert stable["median"] == 1 and stable["population_sd"] > 0
    assert stable["p10"] <= stable["median"] <= stable["p90"]
    assert stable_timing(stable, config)
    assert not stable_timing(shifted, config)
    assert not stable_timing(timing_stats([1, 1]), config)


def test_epoch_projection_includes_tails_and_checkpoint():
    assert epoch_steps(34728, 32) == {"full_steps": 1085, "tail_size": 8, "steps": 1086}
    assert epoch_steps(5789, 32) == {"full_steps": 180, "tail_size": 29, "steps": 181}
    configuration = {
        "status": "completed",
        "batch_size": 32,
        "track": "A",
        "checkpoint_save_seconds": 4.0,
        "checkpoint_reload_seconds": 5.0,
        "profiles": {
            name: {
                "timing": {
                    "total_seconds": {"p10": seconds * 0.9, "median": seconds, "p90": seconds * 1.1}
                }
            }
            for name, seconds in (
                ("train_full", 2),
                ("train_tail", 0.3),
                ("validation_full", 1),
                ("validation_tail", 0.7),
            )
        },
    }
    projection = project_training(configuration, 34728, 5789)
    median = projection["timing_scenarios"]["median"]
    assert median["training_seconds"] == pytest.approx(2170.3)
    assert median["validation_seconds"] == pytest.approx(180.7)
    assert median["epoch_seconds"] == pytest.approx(2355)
    assert median["epoch_400_hours"] == pytest.approx(2355 * 400 / 3600)
    paired = estimates([configuration, {**configuration, "track": "D"}])
    assert paired["combined_two_trajectories_hours"]["32"]["median"]["epoch_400_hours"] == (
        2 * median["epoch_400_hours"]
    )


def test_resource_reporting_preserves_unmeasured_case(tmp_path):
    config = load_benchmark_config(CONFIG)
    case = {"status": "skipped_memory_guard", "track": "D", "batch_size": 128}
    rows = comparison_rows([case], config)
    assert rows[0]["samples_per_s"] is None
    assert rows[0]["status"] == "skipped_memory_guard"
    assert estimates([case])["combined_two_trajectories_hours"] == {}
    path = Path(tmp_path) / "hardware.json"
    write_json(path, {"available_ram_bytes": available_ram(), **cpu_inventory()})
    report = json.loads(path.read_bytes())
    assert report["available_ram_bytes"] is None or report["available_ram_bytes"] > 0
    assert report["physical_cores"] is None or report["physical_cores"] > 0
