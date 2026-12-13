"""Bounded development-only performance measurements and cost projections."""

import json
import math
import time
from pathlib import Path

import numpy as np
import yaml

from src.data.loader import file_sha256
from src.features.dataset_pipeline import PREPROCESSING, ROOT
from src.features.vocabulary import POSITIONS, SHAPE
from src.models.configuration import load_cnn_configuration
from src.training.batch_loader import (
    BatchLoader,
    SparsePartition,
    balanced_subset,
    load_development_partition,
    verify_feature_seals,
)
from src.training.benchmark_hardware import available_ram

CNN_CONFIG = ROOT / "configs/cnn.yaml"
MODEL_REPORTS = ROOT / "artifacts/models"
DEVELOPMENT_COUNTS = {"train": 34728, "validation": 5789, "test": 17364, "quarantine": 3184}


def load_benchmark_config(path: Path) -> dict:
    conf = yaml.safe_load(path.read_text(encoding="utf-8"))
    counts = (
        "warmup_train_updates",
        "measured_train_updates",
        "warmup_tail_updates",
        "measured_tail_updates",
        "warmup_validation_batches",
        "measured_validation_batches",
        "warmup_validation_tail_batches",
        "measured_validation_tail_batches",
        "pipeline_probe_batches",
        "max_seconds_per_case",
        "max_suite_seconds",
    )
    if (
        conf["version"] != 1
        or conf["batch_sizes"] != [16, 32, 64, 128]
        or conf["seed"] != 42
        or any(type(conf[key]) is not int or conf[key] < 1 for key in counts)
        or not 8 <= conf["measured_train_updates"] <= 24
        or not 0 < conf["stability_max_half_median_drift"] < 1
        or not 0 < conf["stability_max_iqr_ratio"] < 1
        or set(conf["ram_floor_mib"]) != set(conf["batch_sizes"])
        or any(value < 512 for value in conf["ram_floor_mib"].values())
    ):
        raise ValueError("Invalid bounded training benchmark configuration")
    if any(conf[key] > 24 for key in counts if not key.startswith("max_")):
        raise ValueError("Benchmark iteration bound exceeds 24")
    if conf["max_seconds_per_case"] > 180 or conf["max_suite_seconds"] > 1200:
        raise ValueError("Benchmark wall-time bound exceeded")
    return conf


def verify_approved(preprocessed: Path) -> dict:
    split = verify_feature_seals(preprocessed)
    if {name: len(members) for name, members in split["membership"].items()} != DEVELOPMENT_COUNTS:
        raise ValueError("Frozen cohort sizes changed")
    for line in (MODEL_REPORTS / "checksums.sha256").read_text().splitlines():
        digest, name = line.split()
        if file_sha256(MODEL_REPORTS / name) != digest:
            raise ValueError(f"Approved model artifact changed: {name}")
    smoke = json.loads((MODEL_REPORTS / "smoke_training_report.json").read_bytes())
    model = json.loads((MODEL_REPORTS / "model_metadata.json").read_bytes())
    config = load_cnn_configuration(CNN_CONFIG)
    if (
        config.fingerprint != model["configuration_sha256"]
        or config.fingerprint != smoke["cnn_configuration_sha256"]
        or smoke["test_prediction_count"] != 0
        or model["total_parameters"] != 8620545
    ):
        raise ValueError("Approved CNN or smoke evidence changed")
    for track, row in smoke["tracks"].items():
        checkpoint = MODEL_REPORTS / "local/phase05-smoke" / f"smoke_{track}.keras"
        if file_sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError(f"Phase 05 smoke checkpoint changed: {track}")
    build = json.loads((MODEL_REPORTS / "resource_report.json").read_bytes())
    if (
        file_sha256(MODEL_REPORTS / "local/phase05-build/initial_model.keras")
        != build["initial_model_sha256"]
    ):
        raise ValueError("Phase 05 initial checkpoint changed")
    return split


def timing_stats(values: list[float]) -> dict:
    if not values or not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Timings must be finite and nonnegative")
    low, q1, median, q3, high = map(float, np.percentile(values, [10, 25, 50, 75, 90]))
    midpoint = len(values) // 2
    drift = (
        abs(float(np.median(values[:midpoint])) - float(np.median(values[midpoint:]))) / median
        if midpoint and median
        else 0
    )
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "median": median,
        "population_sd": float(np.std(values)),
        "p10": low,
        "p90": high,
        "q1": q1,
        "q3": q3,
        "half_median_relative_drift": drift,
        "iqr_to_median": (q3 - q1) / median if median else 0,
    }


def stable_timing(stats: dict, config: dict) -> bool:
    return (
        stats["count"] >= config["measured_train_updates"]
        and stats["half_median_relative_drift"] <= config["stability_max_half_median_drift"]
        and stats["iqr_to_median"] <= config["stability_max_iqr_ratio"]
    )


def epoch_steps(samples: int, batch_size: int) -> dict:
    if samples < 1 or batch_size < 1:
        raise ValueError("Positive sample and batch sizes required")
    full, tail = divmod(samples, batch_size)
    return {"full_steps": full, "tail_size": tail, "steps": full + bool(tail)}


def development_order(data: SparsePartition, count: int, seed: int) -> np.ndarray:
    if data.partition not in ("train", "validation") or count < 2:
        raise ValueError("Development partition and a balanced sample are required")
    chosen = balanced_subset(data, (count + 1) // 2, seed)
    if data.partition == "train":
        return BatchLoader(data, 1, seed=seed, shuffle=True, rows=chosen).order[:count]
    return chosen[:count]


def vectorized_batch(loader: BatchLoader, index: int) -> tuple[np.ndarray, np.ndarray]:
    data = loader.data
    rows = loader.batch_rows(index)
    starts = data.offsets[rows].astype(np.int64)
    lengths = data.offsets[rows + 1].astype(np.int64) - starts
    origins = np.cumsum(lengths) - lengths
    gather = np.repeat(starts - origins, lengths) + np.arange(lengths.sum())
    dense = np.zeros((len(rows), POSITIONS), dtype=np.float32)
    dense[np.repeat(np.arange(len(rows)), lengths), data.positions[gather]] = 1
    return dense.reshape(len(rows), *SHAPE), data.labels[rows, None]


def benchmark_pipeline(loader: BatchLoader, count: int) -> dict:
    eager, scatter = [], []
    for index in range(count):
        start = time.perf_counter()
        values, labels = loader[index]
        eager.append(time.perf_counter() - start)
        start = time.perf_counter()
        faster, mirrored = vectorized_batch(loader, index)
        scatter.append(time.perf_counter() - start)
        if not np.array_equal(values, faster) or not np.array_equal(labels, mirrored):
            raise ValueError("Vectorized prototype changed a matrix or label")
    return {
        "reference_seconds": timing_stats(eager),
        "vectorized_seconds": timing_stats(scatter),
        "rows_verified": count * loader.batch_size,
        "scope": "Single-threaded materialization probe, with no change to the approved loader",
    }


def phase_spec(config: dict, batch: int) -> list:
    return [
        (
            "train_full",
            "train",
            batch,
            config["warmup_train_updates"],
            config["measured_train_updates"],
        ),
        (
            "train_tail",
            "train",
            DEVELOPMENT_COUNTS["train"] % batch,
            config["warmup_tail_updates"],
            config["measured_tail_updates"],
        ),
        (
            "validation_full",
            "validation",
            batch,
            config["warmup_validation_batches"],
            config["measured_validation_batches"],
        ),
        (
            "validation_tail",
            "validation",
            DEVELOPMENT_COUNTS["validation"] % batch,
            config["warmup_validation_tail_batches"],
            config["measured_validation_tail_batches"],
        ),
    ]


def sample_loaders(train: SparsePartition, val: SparsePartition, config: dict, batch: int) -> dict:
    maximum = max(config["batch_sizes"])
    ranges = {}
    base = {}
    orders = {}
    for part, data in (("train", train), ("validation", val)):
        specs = [entry for entry in phase_spec(config, maximum) if entry[1] == part]
        total_full = maximum * (specs[0][3] + specs[0][4])
        total_tail = maximum * (specs[1][3] + specs[1][4])
        base[part] = data
        orders[part] = development_order(data, total_full + total_tail, config["seed"])
        ranges[part] = {"full": 0, "tail": total_full}
    result = {}
    for name, part, size, warm, measured in phase_spec(config, batch):
        if size:
            offset = ranges[part][name.rsplit("_", 1)[1]]
            rows = orders[part][offset : offset + (warm + measured) * size]
            loader = BatchLoader(base[part], size, seed=config["seed"], rows=rows)
            if len(loader) != warm + measured or len(rows) != size * (warm + measured):
                raise ValueError("Benchmark subsets do not cover the planned steps")
            result[name] = (loader, warm, measured)
    return result


class HeadroomError(RuntimeError):
    def __init__(self, free_bytes: int, completed: int, warmup: int) -> None:
        super().__init__("Available RAM fell below the live 256 MiB guard")
        self.free_bytes = free_bytes
        self.completed_warmups = min(completed, warmup)
        self.completed_measurements = max(0, completed - warmup)


def phase_timing(model, loader: BatchLoader, warm: int, measured: int) -> dict:
    import tensorflow as tf

    from src.training.smoke import tensor_fingerprint, train_step

    fit = loader.data.partition == "train"
    loss_fn = tf.keras.losses.get(model.loss)
    series = []
    for i in range(warm + measured):
        free = available_ram()
        if free is not None and free < 256 * 2**20:
            raise HeadroomError(free, i, warm)
        cpu_start = time.process_time()
        start = time.perf_counter()
        x, y = loader[i]
        dense_done = time.perf_counter()
        tensor = tf.convert_to_tensor(x)
        target = tf.convert_to_tensor(y)
        input_done = time.perf_counter()
        marks = {}

        def observe(name, marks=marks):
            marks[name] = time.perf_counter()

        if fit:
            train_step(model, tensor, target, loss_fn, observe=observe)
            model.optimizer.iterations.numpy()
        else:
            loss = tf.reduce_mean(loss_fn(target, model(tensor, training=False)))
            tf.debugging.assert_all_finite(loss, "Non-finite validation loss")
            loss.numpy()
            observe("forward")
            marks["backward"] = marks["forward"]
        done = time.perf_counter()
        series.append(
            {
                "samples": len(y),
                "total_seconds": done - start,
                "dense_seconds": dense_done - start,
                "tensor_seconds": input_done - dense_done,
                "forward_seconds": marks["forward"] - input_done,
                "backward_seconds": marks["backward"] - marks["forward"],
                "optimizer_seconds": done - marks["backward"] if fit else 0.0,
                "cpu_seconds": time.process_time() - cpu_start,
            }
        )
    selected = series[warm:]
    totals = sum(row["total_seconds"] for row in selected)
    samples = sum(row["samples"] for row in selected)
    cpu = sum(row["cpu_seconds"] for row in selected)
    return {
        "warmup_iterations": series[:warm],
        "measured_iterations": selected,
        "sample_order_sha256": tensor_fingerprint((loader.data.sample_ids[loader.order],)),
        "timing": {
            key: timing_stats([row[key] for row in selected])
            for key in selected[0]
            if key.endswith("_seconds")
        },
        "samples_per_second": samples / totals,
        "cpu_percent_of_one_logical_core": 100 * cpu / totals,
        "device": tensor.device,
    }


def run_case(track: str, batch: int, config: dict, split: dict, scratch: Path) -> dict:
    from src.models.model_factory import build_model, load_model
    from src.models.resources import process_memory
    from src.training.smoke import tensor_fingerprint

    free = available_ram()
    if free is not None and free < config["ram_floor_mib"][batch] * 2**20:
        return {
            "status": "skipped_memory_guard",
            "track": track,
            "batch_size": batch,
            "available_ram_bytes": free,
            "required_mib": config["ram_floor_mib"][batch],
        }
    preprocessed = PREPROCESSING / "local/run-a"
    load_start = time.perf_counter()
    train = load_development_partition(track, "train", split, preprocessed)
    loaded_train = time.perf_counter()
    val = load_development_partition(track, "validation", split, preprocessed)
    loaded_val = time.perf_counter()
    batches = sample_loaders(train, val, config, batch)
    model = build_model(load_cnn_configuration(CNN_CONFIG))
    initial = tensor_fingerprint(model.get_weights())
    train_profiles = {
        name: phase_timing(model, *args)
        for name, args in batches.items()
        if name.startswith("train")
    }
    memory_after_train = process_memory()
    updates = int(model.optimizer.iterations.numpy())
    validation = {
        name: phase_timing(model, *args)
        for name, args in batches.items()
        if name.startswith("validation")
    }
    pipeline = benchmark_pipeline(batches["train_full"][0], config["pipeline_probe_batches"])
    checkpoint = scratch / f"benchmark_{track}_{batch}.keras"
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    start = time.perf_counter()
    model.save(checkpoint)
    saved = time.perf_counter()
    model_bytes = checkpoint.stat().st_size
    loaded = load_model(checkpoint)
    reopened = time.perf_counter()
    if int(loaded.optimizer.iterations.numpy()) != updates:
        raise ValueError("Benchmark reload lost optimizer state")
    checkpoint.unlink()
    return {
        "status": "completed",
        "track": track,
        "batch_size": batch,
        "optimizer_updates_all": updates,
        "initial_weights_sha256": initial,
        "available_ram_before_case_bytes": free,
        "training_loader_seconds": loaded_train - load_start,
        "validation_loader_seconds": loaded_val - loaded_train,
        "sparse_array_bytes_loaded": sum(
            data.offsets.nbytes + data.positions.nbytes for data in (train, val)
        ),
        "profiles": {**train_profiles, **validation},
        "sparse_to_dense_probe": pipeline,
        "memory_after_training": memory_after_train,
        "memory_after_reload": process_memory(),
        "checkpoint_bytes": model_bytes,
        "checkpoint_save_seconds": saved - start,
        "checkpoint_reload_seconds": reopened - saved,
        "test_predictions": 0,
    }


def project_training(case: dict, train_count: int, validation_count: int) -> dict:
    batch = case["batch_size"]
    train = epoch_steps(train_count, batch)
    validation = epoch_steps(validation_count, batch)
    prof = case["profiles"]

    def duration(prefix, step, quantile):
        full = prof[f"{prefix}_full"]["timing"]["total_seconds"][quantile]
        tail = (
            prof[f"{prefix}_tail"]["timing"]["total_seconds"][quantile] if step["tail_size"] else 0
        )
        return step["full_steps"] * full + tail

    estimates = {}
    for key in ("p10", "median", "p90"):
        training_seconds = duration("train", train, key)
        validation_seconds = duration("validation", validation, key)
        per_epoch = training_seconds + validation_seconds + case["checkpoint_save_seconds"]
        estimates[key] = {
            "training_seconds": training_seconds,
            "validation_seconds": validation_seconds,
            "epoch_seconds": per_epoch,
            "epoch_200_hours": per_epoch * 200 / 3600,
            "epoch_400_hours": per_epoch * 400 / 3600,
        }
    return {
        "train_steps": train,
        "validation_steps": validation,
        "timing_scenarios": estimates,
        "checkpoint_save_per_epoch_seconds": case["checkpoint_save_seconds"],
        "checkpoint_reload_once_seconds": case["checkpoint_reload_seconds"],
    }
