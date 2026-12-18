"""Verify the sealed training snapshots and reproduce the development curves."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

import numpy as np

from scripts.audit_gpu_pilots import FIELDS, ROOT, require
from src.data.loader import file_sha256
from src.models.configuration import load_cnn_configuration
from src.training.audit_artifacts import write_audit_json
from src.training.portable_data import TRACKS, verify_development
from src.training.run_store import RunStore, read_json
from src.training.transfer import MANIFEST, verify_tree

ARCHIVES = {
    "A": "de5e7269e8f6105424d17e32489f0e1b1a61489b034b7922a45dffab654077a2",
    "D": "1d4d4d65cf441d4dd9235d7c0330c0c1677fdc153fd833e3245fb3e05a3a5400",
}
RETAINED = {"A": {93, 99, 100}, "D": {17, 99, 100}}


ARCHIVES_200 = {
    "A": "f40f6ddc131899f41473cb87f6f365cabd3cee71bcee954a4e1b4594a60ddd37",
    "D": "040ea05821006d894d067d188f46144398f2354e366e1f438ac0734d953a2298",
}
RETAINED_200 = {"A": {102, 199, 200}, "D": {17, 199, 200}}


ARCHIVES_300 = {
    "A": "daa6a50099526c081a8e402c6b10ee95a75e9a103de8f14a45e77735521573cf",
    "D": "eb419b25b66aa1f683198a5c671856d4cc0e6ab8b8be233fe976a61c121b3660",
}
RETAINED_300 = {"A": {102, 200, 299, 300}, "D": {17, 200, 299, 300}}
ARCHIVES_400 = {
    "A": "e8c305fe113ab0c9e6ca474012b8f8cd1f9c462350243b741d32d478b8612755",
    "D": "0eefb354e9fb78145cdb0bc8c217e19197967471af3fb1cd2bab788eae22ca7f",
}
RETAINED_400 = {"A": {102, 200, 399, 400}, "D": {17, 200, 399, 400}}
RESTARTS_400 = {"A": (267, 307), "D": (167, 375)}
BUNDLE_SHA256 = "5a1724b9fe487df47dad2ee746e2850441271ec108bea50ecc36c41be8c546a3"


def verify_previous(snapshot, track, previous_endpoint, archives, current_manifest):
    name = f"CNN-{track}-400"
    previous = snapshot.parent / f"segment-{previous_endpoint}"
    archive = previous / "archives" / f"{name}.zip"
    require(
        file_sha256(archive)
        == archives[track]
        == archive.with_suffix(".sha256").read_text().strip(),
        "Previous archive seal mismatch",
    )
    manifest = verify_tree(previous / name, "phase06b-results")
    with ZipFile(archive) as source:
        require(json.loads(source.read(MANIFEST)) == manifest, "Previous manifest changed")
    require(
        {entry.name for entry in (previous / name).iterdir()}
        == set(manifest["files"]) | {MANIFEST},
        "Unexpected previous snapshot members",
    )
    for epoch in range(1, previous_endpoint + 1):
        filename = f"epoch-{epoch:03d}.json"
        require(
            manifest["files"][filename] == current_manifest["files"][filename],
            f"Previous record changed: {track} epoch {epoch}",
        )
    for filename in set(manifest["files"]) & set(current_manifest["files"]):
        if filename.endswith(".keras"):
            require(
                manifest["files"][filename] == current_manifest["files"][filename],
                f"Previously retained checkpoint changed: {track} {filename}",
            )


def audit(snapshot, bundle, endpoint=100):
    from src.models.model_factory import build_model, load_model
    from src.training.smoke import tensor_fingerprint

    archives, retained = {
        100: (ARCHIVES, RETAINED),
        200: (ARCHIVES_200, RETAINED_200),
        300: (ARCHIVES_300, RETAINED_300),
        400: (ARCHIVES_400, RETAINED_400),
    }[endpoint]
    if endpoint >= 300:
        bundle_archive = ROOT / "artifacts/models/local/phase06b-release/development-v1.zip"
        require(file_sha256(bundle_archive) == BUNDLE_SHA256, "Development ZIP seal mismatch")
        with ZipFile(bundle_archive) as source:
            require(
                json.loads(source.read(MANIFEST)) == read_json(bundle / MANIFEST),
                "Development ZIP and extracted manifest differ",
            )
    sealed = verify_development(bundle)
    config = load_cnn_configuration(bundle / "configs/cnn.yaml")
    require(config.fingerprint == sealed["metadata"]["model_sha256"], "CNN seal mismatch")
    expected = build_model(config)
    init = tensor_fingerprint(expected.get_weights())
    digest = hashlib.sha256(json.dumps(sealed, sort_keys=True).encode()).hexdigest()
    pilots = read_json(ROOT / "artifacts/models/gpu_pilot_report.json")
    require(init == pilots["initial_weights_sha256"], "Initialization differs from approved seed")
    results = {
        "epoch": endpoint,
        "initial_weights_sha256": init,
        "bundle_manifest_sha256": digest,
        "input_lineage": sealed["metadata"],
        "tracks": {},
    }
    for track in TRACKS:
        name = f"CNN-{track}-400"
        path = snapshot / name
        archive = snapshot / "archives" / f"{name}.zip"
        sha256 = file_sha256(archive)
        require(
            sha256 == archives[track] == archive.with_suffix(".sha256").read_text().strip(),
            f"Archive or sidecar SHA-256 mismatch for {track}",
        )
        manifest = verify_tree(path, "phase06b-results")
        with ZipFile(archive) as source:
            names = source.namelist()
            require(
                len(names) == len(set(names))
                and set(names) == set(manifest["files"]) | {MANIFEST}
                and json.loads(source.read(MANIFEST)) == manifest,
                "Imported ZIP manifest differs",
            )
        identity = {
            "profile": "gpu",
            "track": track,
            "experiment": name,
            "bundle_manifest_sha256": digest,
            "input_lineage": sealed["metadata"],
            "epochs": 400,
            "budgets": [200, 400],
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
        }
        require(
            read_json(path / "run.json") == identity
            and manifest["metadata"]
            == {
                "identity": identity,
                "kind": "phase06b-results",
                "completed_epochs": endpoint,
            },
            "Full trajectory identity mismatch",
        )
        store = RunStore(path, identity)
        require(
            len(store.history) == endpoint and store.retained_epochs() == retained[track],
            "Unexpected epoch progress or retention",
        )
        require(
            read_json(path / "initialization.json") == {"weights_sha256": init},
            "Initialization differs between trajectories",
        )
        files = set(manifest["files"])
        runtimes = {name for name in files if re.fullmatch(r"runtime-from-\d{3}\.json", name)}
        require(
            runtimes >= {"runtime-from-000.json", "runtime-from-001.json"},
            "Missing startup or resume runtime",
        )
        required = {"run.json", "history.csv", "metrics.json", "initialization.json"} | runtimes
        required.update(store.marker(epoch).name for epoch in range(1, endpoint + 1))
        required.update(store.checkpoint(epoch).name for epoch in retained[track])
        require(
            files == required and {f.name for f in path.iterdir()} == required | {MANIFEST},
            "Unexpected files, or inputs/predictions outside the approved export schema",
        )
        for runtime_file in sorted(runtimes):
            runtime = read_json(path / runtime_file)
            python_version = "3.12.13"
            if endpoint == 300 and (track, runtime_file) in {
                ("A", "runtime-from-267.json"),
                ("D", "runtime-from-200.json"),
            }:
                python_version = "3.12.16"
            if endpoint == 400:
                patch_boundary = 267 if track == "A" else 200
                invocation = int(runtime_file[13:16])
                if invocation >= patch_boundary:
                    python_version = "3.12.16"
                require(
                    runtime["versions"]
                    == {
                        "tensorflow": "2.19.1",
                        "keras": "3.10.0",
                        "numpy": "2.1.3",
                        "PyYAML": "6.0.2",
                    }
                    and runtime["tensorflow_build"]["cuda_version"] == "12.5.1"
                    and runtime["tensorflow_build"]["cudnn_version"] == "9",
                    "Final CUDA or dependency evidence mismatch",
                )
            require(
                runtime["python"] == python_version
                and runtime["versions"]["tensorflow"] == "2.19.1"
                and runtime["versions"]["keras"] == "3.10.0"
                and runtime["gpus"][0]["device_name"] == "Tesla T4"
                and all(
                    runtime["gpu_probe"][direction].endswith("/device:GPU:0")
                    for direction in ("forward", "backward")
                ),
                "Runtime evidence mismatch",
            )
        if endpoint == 200:
            previous = snapshot.parent / "segment-100" / name
            prior_archive = snapshot.parent / "segment-100" / "archives" / f"{name}.zip"
            require(file_sha256(prior_archive) == ARCHIVES[track], "Prior archive seal mismatch")
            with ZipFile(prior_archive) as source:
                prior_files = json.loads(source.read(MANIFEST))["files"]
            for epoch in range(1, 101):
                filename = store.marker(epoch).name
                require(
                    file_sha256(previous / filename)
                    == prior_files[filename]
                    == manifest["files"][filename],
                    f"Segment 1 record changed: {track} epoch {epoch}",
                )
            require("runtime-from-100.json" in runtimes, "Missing Segment 2 runtime record")
            if track == "D":
                require("runtime-from-167.json" in runtimes, "Missing epoch-167 resume evidence")
        if endpoint >= 300:
            verify_previous(snapshot, track, 100, ARCHIVES, manifest)
            verify_previous(snapshot, track, 200, ARCHIVES_200, manifest)
            restart = 267 if track == "A" else 167
            require(
                {"runtime-from-200.json", f"runtime-from-{restart:03d}.json"} <= runtimes,
                "Missing resume evidence",
            )
        if endpoint == 400:
            verify_previous(snapshot, track, 300, ARCHIVES_300, manifest)
            starts = {0, 1, 100, 200, 300, *RESTARTS_400[track]}
            require(
                runtimes == {f"runtime-from-{n:03d}.json" for n in starts},
                "Final runtime inventory differs",
            )
        checkpoints = {}
        for epoch in sorted(retained[track]):
            checkpoint = store.checkpoint(epoch)
            restored = load_model(checkpoint)
            require(
                restored.to_json() == expected.to_json()
                and restored.count_params() == 8620545
                and restored.get_compile_config() == expected.get_compile_config(),
                "Checkpoint architecture or compile configuration mismatch",
            )
            iterations = int(restored.optimizer.iterations.numpy())
            checkpoint_hash = file_sha256(checkpoint)
            require(
                iterations == epoch * 1086
                and checkpoint_hash == store.history[epoch - 1]["checkpoint_sha256"]
                and all(np.isfinite(weight).all() for weight in restored.get_weights()),
                "Checkpoint weights, checksum, or optimizer state mismatch",
            )
            checkpoints[str(epoch)] = {
                "optimizer_iterations": iterations,
                "sha256": checkpoint_hash,
            }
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
        require(
            history
            == [
                {
                    "epoch": row["epoch"],
                    "optimizer_iterations": row["optimizer_iterations"],
                    "peak_rss_bytes": row["memory"]["peak_rss_bytes"],
                    **row["metrics"],
                }
                for row in store.history
            ],
            "History and epoch chain disagree",
        )
        require(
            all(
                all(np.isfinite(row[key]) for key in FIELDS)
                and all(0 <= row[key] <= 1 for key in ("accuracy", "val_accuracy"))
                and min(row["loss"], row["val_loss"]) >= 0
                and row["seconds"] > 0
                for row in history
            ),
            "Missing or invalid epoch metrics",
        )
        budgets = {}
        for budget in (200, 400):
            if budget <= endpoint:
                rows = history[:budget]
                budgets[str(budget)] = {
                    "fixed_epoch": store.history[budget - 1],
                    "best_validation": store.history[store.best_epoch(budget) - 1],
                    "mean_train_accuracy": mean(row["accuracy"] for row in rows),
                    "mean_validation_accuracy": mean(row["val_accuracy"] for row in rows),
                }
        require(
            read_json(path / "metrics.json")
            == {
                "completed_epochs": endpoint,
                "budgets": budgets,
                "last": store.history[-1],
            },
            "Exported metrics disagree with epoch records",
        )
        best_accuracy = max(history, key=lambda row: row["val_accuracy"])
        best_loss = min(history, key=lambda row: row["val_loss"])
        require(best_accuracy["epoch"] == store.best_epoch(endpoint), "Selection rule mismatch")
        duration = sum(row["seconds"] for row in history)
        pilot = pilots["pilot"][track]
        results["tracks"][track] = {
            "archive_sha256": sha256,
            "archive_bytes": archive.stat().st_size,
            "runtime": {name: read_json(path / name) for name in sorted(runtimes)},
            "checkpoints": checkpoints,
            "history": history,
            "final": history[-1],
            "mean": {key: mean(row[key] for row in history) for key in FIELDS},
            "best_validation_accuracy": best_accuracy,
            "minimum_validation_loss": best_loss,
            "gap_points": 100 * (history[-1]["accuracy"] - history[-1]["val_accuracy"]),
            "recorded_seconds": duration,
            **(
                {"median_epoch_seconds": median(row["seconds"] for row in history)}
                if endpoint >= 300
                else {}
            ),
            **(
                {"remaining_300_hours": duration * 3 / 3600}
                if endpoint == 100
                else {
                    "segment_recorded_seconds": sum(row["seconds"] for row in history[-100:]),
                    "remaining_projected_hours": (
                        mean(row["seconds"] for row in history[-100:]) * (400 - endpoint) / 3600
                    ),
                }
            ),
            "independent_pilot_epoch_5": pilot["final"],
            "full_trajectory_epoch_5": history[4],
        }
        if endpoint == 400:
            run = results["tracks"][track]
            run["budget_metrics"] = {
                str(budget): {
                    **budgets[str(budget)],
                    "minimum_validation_loss": min(history[:budget], key=lambda r: r["val_loss"]),
                    "recorded_seconds": sum(row["seconds"] for row in history[:budget]),
                    "mean_epoch_seconds": mean(row["seconds"] for row in history[:budget]),
                    "median_epoch_seconds": median(row["seconds"] for row in history[:budget]),
                }
                for budget in (200, 400)
            }
            run["segment_seconds"] = [
                sum(row["seconds"] for row in history[start : start + 100])
                for start in range(0, 400, 100)
            ]
            run["interruptions"] = [
                {
                    "after_epoch": epoch,
                    "before_updates": history[epoch - 1]["optimizer_iterations"],
                    "after_updates": history[epoch]["optimizer_iterations"],
                }
                for epoch in RESTARTS_400[track]
            ]
    return results


def render(results, output):
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.titleweight": "bold"})
    endpoint = results["epoch"]
    if endpoint >= 300:
        render_matched(results, output, plt)
        return
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0), layout="constrained")
    for index, (track, run) in enumerate(results["tracks"].items()):
        rows = run["history"]
        for col, (metric, label, factor, key) in enumerate(
            (
                ("accuracy", "Accuracy (%)", 100, "best_validation_accuracy"),
                ("loss", "Binary cross-entropy", 1, "minimum_validation_loss"),
            )
        ):
            ax = axes[index, col]
            for prefix, split, color, line in (
                ("", "Training", "#0072B2", "-"),
                ("val_", "Validation", "#D55E00", "--"),
            ):
                ax.plot(
                    [row["epoch"] for row in rows],
                    [row[prefix + metric] * factor for row in rows],
                    label=split,
                    color=color,
                    linestyle=line,
                    linewidth=1.6,
                )
            best = run[key]
            ax.scatter(
                best["epoch"],
                factor * best["val_" + metric],
                color="#D55E00",
                edgecolor="white",
                zorder=4,
                s=38,
            )
            ax.axvline(best["epoch"], color="#666666", linewidth=0.8, alpha=0.65)
            ax.set(
                title=f"Track {track} · {metric.title()}",
                ylabel=label,
                xlim=(1, endpoint),
                xticks=[1, endpoint // 4, endpoint // 2, 3 * endpoint // 4, endpoint],
            )
            if index == 1:
                ax.set_xlabel("Epoch")
            ax.set_ylim((35, 101) if metric == "accuracy" else (0, None))
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncol=2)
    fig.savefig(output / f"segment_{endpoint}_curves.png", dpi=300)
    fig.savefig(output / f"segment_{endpoint}_curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def render_matched(results, output, plt):
    endpoint = results["epoch"]
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True, layout="constrained")
    fields = (
        ("accuracy", "Training accuracy", 100),
        ("val_accuracy", "Validation accuracy", 100),
        ("loss", "Training loss", 1),
        ("val_loss", "Validation loss", 1),
    )
    for ax, (field, title, scale) in zip(axes.flat, fields, strict=False):
        for track, color in (("A", "#0072B2"), ("D", "#D55E00")):
            run = results["tracks"][track]
            rows = run["history"]
            ax.plot(
                [row["epoch"] for row in rows],
                [row[field] * scale for row in rows],
                color=color,
                label=f"Track {track}",
                linewidth=1.15,
            )
            if field == "val_accuracy":
                best = run["best_validation_accuracy"]
                ax.scatter(best["epoch"], best[field] * scale, color=color, s=22, zorder=4)
        ax.set(title=title, ylabel="Percent" if scale == 100 else "Binary cross-entropy")
    for ax, (track, run) in zip(axes[-1], results["tracks"].items(), strict=True):
        rows = run["history"]
        ax.plot(
            [row["epoch"] for row in rows],
            [100 * (row["accuracy"] - row["val_accuracy"]) for row in rows],
            color="#60408A",
        )
        ax.set(title=f"Track {track} accuracy gap", ylabel="Percentage points", xlabel="Epoch")
    for ax in axes.flat:
        for epoch in range(100, endpoint + 1, 100):
            ax.axvline(epoch, color="#666666", alpha=0.5, linewidth=0.8, zorder=0)
        restarts = [(167, "#D55E00"), (267, "#0072B2")]
        if endpoint == 400:
            restarts.extend([(307, "#0072B2"), (375, "#D55E00")])
        for epoch, color in restarts:
            ax.axvline(epoch, color=color, alpha=0.5, linestyle="--", linewidth=0.8, zorder=0)
        ax.set(xlim=(1, endpoint + 3), xticks=[1, *range(50, endpoint + 1, 50)])
        ax.grid(axis="y", alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="outside lower center",
        ncol=2,
        title="Dots mark best validation accuracy. Dashed lines mark interruptions.",
    )
    if endpoint == 400:
        from matplotlib.backends.backend_pdf import PdfPages

        with PdfPages(output / "segment_400_curves.pdf", metadata={"CreationDate": None}) as pdf:
            pdf.savefig(fig)
            budget_fig = render_fixed_budgets(results, plt)
            pdf.savefig(budget_fig)
            plt.close(budget_fig)
    else:
        fig.savefig(output / f"segment_{endpoint}_curves.pdf", metadata={"CreationDate": None})
    fig.savefig(output / f"segment_{endpoint}_curves.png", dpi=300)
    plt.close(fig)


def render_fixed_budgets(results, plt):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for ax, metric, ylabel, factor in (
        (axes[0], "val_accuracy", "Validation accuracy (%)", 100),
        (axes[1], "val_loss", "Validation binary cross-entropy", 1),
    ):
        for track, color in (("A", "#0072B2"), ("D", "#D55E00")):
            rows = results["tracks"][track]["history"]
            values = [rows[epoch - 1][metric] * factor for epoch in (200, 400)]
            ax.plot((200, 400), values, marker="o", color=color, label=f"Track {track}")
        ax.set(xlabel="Fixed checkpoint epoch", ylabel=ylabel, xticks=[200, 400])
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Development validation at fixed training budgets")
    return fig


def checkpoint_selection(results, snapshot):
    manifest = {
        "selection_rule": "Earliest maximum validation accuracy within each budget",
        "classification_threshold": 0.5,
        "input_lineage": results["input_lineage"],
        "tracks": {},
    }
    for track, run in results["tracks"].items():
        roles = {}
        for budget, summary in run["budget_metrics"].items():
            for role in ("fixed_epoch", "best_validation"):
                epoch = summary[role]["epoch"]
                evidence = run["checkpoints"][str(epoch)]
                path = snapshot / f"CNN-{track}-400" / f"epoch-{epoch:03d}.keras"
                require(
                    file_sha256(path) == evidence["sha256"], "Checkpoint selection hash mismatch"
                )
                roles[f"{budget}_{role}"] = {
                    "epoch": epoch,
                    "path": path.resolve().relative_to(ROOT).as_posix(),
                    **evidence,
                }
        manifest["tracks"][track] = roles
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "bundle", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epoch", type=int, choices=(100, 200, 300, 400), default=100)
    args = parser.parse_args()
    evidence = audit(args.snapshot, args.bundle, args.epoch)
    args.output.mkdir(parents=True, exist_ok=True)
    write_audit_json(args.output / f"segment_{args.epoch}_audit.json", evidence)
    render(evidence, args.output)
    if args.epoch == 400:
        selection = checkpoint_selection(evidence, args.snapshot)
        write_audit_json(args.output / "final_checkpoint_selection.json", selection)
