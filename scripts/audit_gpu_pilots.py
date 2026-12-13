"""Audit imported GPU pilots and reproduce development metrics and figures."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from src.data.loader import file_sha256
from src.models.configuration import load_cnn_configuration
from src.training.portable_data import TRACKS, load_partition, verify_development
from src.training.run_store import RunStore, read_json
from src.training.transfer import MANIFEST, verify_tree

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("loss", "accuracy", "val_loss", "val_accuracy", "seconds")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(results, bundle, downloads):
    from src.models.model_factory import build_model, load_model
    from src.training.smoke import tensor_fingerprint

    sealed = verify_development(bundle)
    config = load_cnn_configuration(bundle / "configs/cnn.yaml")
    require(config.fingerprint == sealed["metadata"]["model_sha256"], "CNN seal mismatch")
    expected = build_model(config)
    initialization = tensor_fingerprint(expected.get_weights())
    manifest_digest = hashlib.sha256(json.dumps(sealed, sort_keys=True).encode()).hexdigest()
    cpu = read_json(ROOT / "artifacts/benchmarks/training_cost_estimates.json")
    report = {
        "initial_weights_sha256": initialization,
        "input_lineage": sealed["metadata"],
        "bundle_manifest_sha256": manifest_digest,
        "approved_configuration": asdict(config),
        "pilot": {},
    }
    for track in TRACKS:
        path = results / f"Pilot-{track}"
        source = downloads / f"Pilot-{track}.zip"
        digest = file_sha256(source)
        require(
            digest == source.with_suffix(".sha256").read_text().strip().lower(),
            f"ZIP checksum mismatch for {track}",
        )
        manifest = verify_tree(path, "phase06b-results")
        with ZipFile(source) as archive:
            require(json.loads(archive.read(MANIFEST)) == manifest, "Imported manifest changed")
        identity = read_json(path / "run.json")
        require(
            manifest["metadata"]
            == {
                "identity": identity,
                "kind": "phase06b-results",
                "completed_epochs": 5,
            },
            "Result manifest identity mismatch",
        )
        require(
            identity
            == {
                "profile": "gpu",
                "track": track,
                "experiment": f"Pilot-{track}",
                "bundle_manifest_sha256": manifest_digest,
                "input_lineage": sealed["metadata"],
                "epochs": 5,
                "budgets": [5],
                "steps": 1086,
                "validation_steps": 181,
                "train_rows": 34728,
                "validation_rows": 5789,
                "dtype": "float32",
                "batch_size": config.batch_size,
                "optimizer": config.optimizer,
                "learning_rate": config.learning_rate,
                "seed": config.seed,
                "loss": config.loss,
                "threshold": config.threshold,
            },
            "Frozen development or CNN identity mismatch",
        )
        store = RunStore(path, identity)
        require(len(store.history) == 5, "Incomplete pilot")
        epochs = store.retained_epochs()
        allowed = {
            "run.json",
            "history.csv",
            "metrics.json",
            "initialization.json",
            "runtime-from-000.json",
        }
        allowed.update(store.marker(epoch).name for epoch in range(1, 6))
        allowed.update(store.checkpoint(epoch).name for epoch in epochs)
        require(set(manifest["files"]) == allowed, "Unexpected pilot archive members")
        require(
            {f.name for f in path.iterdir()} == allowed | {MANIFEST}, "Unexpected extracted files"
        )
        require(
            read_json(path / "initialization.json")["weights_sha256"] == initialization,
            "Initial weights mismatch",
        )
        checkpoints = {}
        for epoch in sorted(epochs):
            checkpoint = store.checkpoint(epoch)
            restored = load_model(checkpoint)
            require(
                restored.to_json() == expected.to_json()
                and restored.count_params() == 8620545
                and restored.get_compile_config() == expected.get_compile_config(),
                "Saved architecture or optimizer configuration mismatch",
            )
            iterations = int(restored.optimizer.iterations.numpy())
            require(iterations == epoch * 1086, "Restored optimizer iterations mismatch")
            require(
                all(np.isfinite(weight).all() for weight in restored.get_weights()),
                "Invalid checkpoint weights",
            )
            checkpoints[str(epoch)] = {"iterations": iterations, "sha256": file_sha256(checkpoint)}
        with (path / "history.csv").open(newline="", encoding="utf-8") as stream:
            history = [
                {
                    key: int(value)
                    if key in {"epoch", "optimizer_iterations", "peak_rss_bytes"}
                    else float(value)
                    for key, value in row.items()
                }
                for row in csv.DictReader(stream)
            ]
        strict = [
            {
                "epoch": row["epoch"],
                "optimizer_iterations": row["optimizer_iterations"],
                "peak_rss_bytes": row["memory"]["peak_rss_bytes"],
                **row["metrics"],
            }
            for row in store.history
        ]
        require(history == strict, "CSV and epoch records disagree")
        averages = {field: mean(row[field] for row in history) for field in FIELDS}
        best = store.best_epoch(5)
        require(
            read_json(path / "metrics.json")
            == {
                "completed_epochs": 5,
                "budgets": {
                    "5": {
                        "fixed_epoch": store.history[4],
                        "best_validation": store.history[best - 1],
                        "mean_train_accuracy": averages["accuracy"],
                        "mean_validation_accuracy": averages["val_accuracy"],
                    }
                },
                "last": store.history[4],
            },
            "Exported summary disagrees with recomputed history",
        )
        runtime = read_json(path / "runtime-from-000.json")
        require(
            runtime["gpus"][0]["device_name"] == "Tesla T4"
            and all(
                runtime["gpu_probe"][direction].endswith("/device:GPU:0")
                for direction in ("forward", "backward")
            ),
            "Missing Tesla T4 forward/backward evidence",
        )
        development = {}
        for split in ("train", "validation"):
            partition = load_partition(bundle, track, split)
            active = np.diff(partition.offsets)
            development[split] = {
                "anomalous_fraction": float(partition.labels.mean()),
                "median_active_cells": float(np.median(active)),
                "mean_active_cells": float(active.mean()),
            }
        cpu_seconds = cpu["per_track"][track]["32"]["timing_scenarios"]["median"]["epoch_seconds"]
        report["pilot"][track] = {
            "archive_sha256": digest,
            "archive_bytes": source.stat().st_size,
            "checkpoint_audit": checkpoints,
            "runtime": runtime,
            "history": history,
            "final": history[-1],
            "mean": averages,
            "best_validation_epoch": best,
            "accuracy_gap_points": (history[-1]["accuracy"] - history[-1]["val_accuracy"]) * 100,
            "cpu_reference_seconds_per_epoch": cpu_seconds,
            "gpu_projection_400_hours": averages["seconds"] * 400 / 3600,
            "cpu_to_gpu_timing_ratio": cpu_seconds / averages["seconds"],
            "development": development,
        }
    report["combined_gpu_projection_400_hours"] = sum(
        run["gpu_projection_400_hours"] for run in report["pilot"].values()
    )
    report["combined_cpu_projection_400_hours"] = cpu["combined_two_trajectories_hours"]["32"][
        "median"
    ]["epoch_400_hours"]
    return report


def render(report, output):
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), layout="constrained")
    for track, color, marker in (("A", "#0072B2", "o"), ("D", "#D55E00", "s")):
        rows = report["pilot"][track]["history"]
        for ax, metric, scale in zip(axes, ("accuracy", "loss"), (100, 1), strict=True):
            for split, prefix, style in (("Train", "", "-"), ("Validation", "val_", "--")):
                ax.plot(
                    [row["epoch"] for row in rows],
                    [row[prefix + metric] * scale for row in rows],
                    color=color,
                    marker=marker,
                    linestyle=style,
                    label=f"{track} · {split}",
                )
    for ax, title, ylabel in zip(
        axes, ("Accuracy", "Binary cross-entropy"), ("Accuracy (%)", "Loss"), strict=True
    ):
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel, xticks=range(1, 6))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(35, 100)
    axes[1].set_ylim(bottom=0)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncol=4, fontsize=8)
    for suffix in ("png", "pdf"):
        options = {"dpi": 300} if suffix == "png" else {"metadata": {"CreationDate": None}}
        fig.savefig(output / f"gpu_pilot_curves.{suffix}", **options)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "bundle", "downloads", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evidence = audit(args.results, args.bundle, args.downloads)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "gpu_pilot_report.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )
    render(evidence, args.output)
