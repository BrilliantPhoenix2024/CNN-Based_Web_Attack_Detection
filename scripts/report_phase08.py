"""Verify Phase 08 aggregate evidence and render its scientific figures."""

import argparse
import csv
from pathlib import Path

import numpy as np

from scripts import evaluate_phase07 as approved
from scripts.phase08_baselines import (
    LOCAL,
    METRICS,
    PHASE07,
    PRED07,
    PROTOCOL,
    PUBLIC,
    dev_rows,
    load_selected,
    scores,
)
from scripts.report_phase07 import score_metrics, verify_aggregates
from src.data.loader import file_sha256

AGGREGATES = (
    "experimental_protocol.json",
    "baseline_metrics.csv",
    "baseline_metrics.json",
    "feature_sensitivity.json",
    "collision_analysis.json",
    "distribution_shift.json",
    "quarantine_analysis.json",
    "evaluation_figures.pdf",
)


def grouped_bars(ax, data, fields, title, *, percentages=True):
    names = list(data)
    x = np.arange(len(names))
    width = 0.78 / len(fields)
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    for pos, (field, label) in enumerate(fields):
        values = [data[k][field] for k in names]
        ax.bar(
            x + width * (pos - (len(fields) - 1) / 2),
            [np.nan if v is None else v * (100 if percentages else 1) for v in values],
            width,
            label=label,
            color=colors[pos],
        )
    ax.set(title=title, ylabel="Percent" if percentages else "Score", xticks=x, xticklabels=names)
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(fields), fontsize=8
    )


def render(out, baseline, cnn, curves, sensitivity, collision, shift, quarantine):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.titleweight": "bold"})
    classical = {k.replace("_", " "): v["metrics"] for k, v in baseline["test"].items()}
    reference = {f"CNN {k}": m for k, m in cnn.items()}
    paired = classical | reference
    with PdfPages(out / "evaluation_figures.pdf", metadata={"CreationDate": None}) as pdf:
        fig, axes = plt.subplots(3, 1, figsize=(10, 9), layout="constrained")
        grouped_bars(
            axes[0],
            paired,
            (("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced"), ("f1", "F1")),
            "Independent test classification",
        )
        grouped_bars(
            axes[1],
            paired,
            (("roc_auc", "ROC-AUC"), ("average_precision", "AP")),
            "Independent test probability ranking",
        )
        grouped_bars(
            axes[2],
            paired,
            (("fpr", "False positive"), ("fnr", "False negative")),
            "Independent test class-specific errors",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, (roc, pr) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for name, curve in curves.items():
            roc.plot(curve["fpr"], curve["recall"], label=name)
            pr.plot(curve["recall"], curve["precision"], label=name)
        roc.plot((0, 1), (0, 1), ":", color="#777777")
        pr.axhline(7472 / 17364, linestyle=":", color="#777777")
        roc.set(title="Baseline ROC", xlabel="False positive rate", ylabel="True positive rate")
        pr.set(title="Baseline precision-recall", xlabel="Recall", ylabel="Precision")
        pr.legend(frameon=False, fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
        for ax, (model, m) in zip(axes.flat, classical.items(), strict=True):
            mat = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=9892)
            for i, row in enumerate(mat):
                for j, v in enumerate(row):
                    ax.text(
                        j,
                        i,
                        f"{v:,}",
                        va="center",
                        ha="center",
                        color="white" if v > 4800 else "#222222",
                    )
            ax.set(
                title=model,
                xlabel="Predicted",
                ylabel="Observed",
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["Normal", "Anomalous"],
                yticklabels=["Normal", "Anomalous"],
            )
        fig.suptitle("Baseline independent test confusion matrices")
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        for ax, track in zip(axes[0], ("A", "D"), strict=True):
            labels = ("0", "1-5", "6-20", "21-40", "41-80", "81-160", "161-320", "321-640", "641+")
            for part, counts in shift["tracks"][track]["density_counts"].items():
                ax.plot(labels, 100 * np.asarray(counts) / sum(counts), "o-", label=part)
            ax.set(
                title=f"Track {track} active cells",
                xlabel="Nonzero cells per request",
                ylabel="Partition share (%)",
            )
            ax.tick_params(axis="x", labelrotation=35)
            ax.legend(frameon=False)
        a = collision["tracks"]["A"]["frozen_cnn_errors"]
        grouped_bars(
            axes[1, 0],
            {
                key: {
                    "match": row["development_matrix_match"]["error_rate"],
                    "other": row["other"]["error_rate"],
                }
                for key, row in a.items()
            },
            (("match", "Matrix match"), ("other", "No match")),
            "Track A collision association",
        )
        grouped_bars(
            axes[1, 1],
            {k.replace("_", " "): v["validation"] for k, v in sensitivity["ablation"].items()},
            (("balanced_accuracy", "Balanced accuracy"), ("f1", "F1")),
            "Development-only ablations",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
        grouped_bars(
            axes[0],
            {
                k.replace("_", " "): v["metrics"]
                for k, v in (quarantine["baselines"] | quarantine["cnn"]).items()
            },
            (("balanced_accuracy", "Balanced"), ("recall", "Recall"), ("fpr", "FPR")),
            "Separate quarantine diagnostic",
        )
        labels = {
            "method0_include0": "base",
            "method0_include1": "+quarantine",
            "method1_include0": "+method",
            "method1_include1": "+both",
        }
        grouped_bars(
            axes[1],
            {
                f"{k[0]} {labels[k[2:]]}": {
                    "dev": v["retained_validation"]["balanced_accuracy"],
                    "held": v.get("separate_quarantine_fold", {}).get("balanced_accuracy"),
                }
                for k, v in sensitivity["method_quarantine"].items()
            },
            (("dev", "Retained validation"), ("held", "Held quarantine")),
            "Group-aware method and quarantine-fit sensitivity",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        train = {}
        for key, row in baseline["selection"]["selected"].items():
            train[key.replace("_", " ")] = row["candidates"][row["grid_index"]]["fit_seconds"]
        audit = approved.read(Path("artifacts/models/phase06c/segment_400_audit.json"))
        train.update({f"CNN {k} GPU": r["recorded_seconds"] for k, r in audit["tracks"].items()})
        left.barh(list(train), list(train.values()), color="#0072B2")
        left.set(
            title="Selected fits and full CNN trajectories",
            xlabel="Seconds (log scale)",
            xscale="log",
        )
        durations = {
            k.replace("_", " "): r["inference_seconds"]
            for k, r in baseline["test"].items()
            if k not in {"majority", "class_prior"}
        }
        durations.update(
            {
                f"CNN {k}": r["inference_seconds"]
                for k, r in approved.read(PHASE07 / "evaluation_manifest.json")["unique"].items()
            }
        )
        right.barh(list(durations), list(durations.values()), color="#D55E00")
        right.set(title="Primary test CPU inference", xlabel="Seconds (log scale)", xscale="log")
        pdf.savefig(fig)
        plt.close(fig)


def assemble():
    verify_aggregates(PHASE07)
    baseline = approved.read(PUBLIC / "baseline_metrics.json")
    if "training" not in baseline:
        selection, models = load_selected()
        baseline["training"] = {}
        for track in ("A", "D"):
            x, y = dev_rows(track, "train")
            for key, model in models.items():
                if key.startswith(track + "_"):
                    baseline["training"][key] = score_metrics(y, scores(model, x))[0]
        y = dev_rows("A", "train")[1]
        baseline["training"]["majority"] = score_metrics(y, np.zeros(len(y)))[0]
        baseline["training"]["class_prior"] = score_metrics(
            y, np.full(len(y), selection["training_prior"])
        )[0]
        approved.write(PUBLIC / "baseline_metrics.json", baseline)

    sensitivity = approved.read(PUBLIC / "feature_sensitivity.json")
    collision = approved.read(PUBLIC / "collision_analysis.json")
    shift = approved.read(PUBLIC / "distribution_shift.json")
    quarantine = approved.read(PUBLIC / "quarantine_analysis.json")
    cnn = approved.read(PHASE07 / "evaluation_metrics.json")["unique"]
    approved.require(
        baseline["selection"]["protocol_sha256"]
        == file_sha256(PROTOCOL)
        == sensitivity["protocol_sha256"],
        "Protocol seal differs",
    )
    curves = {}
    split = approved.read(approved.SPLIT)
    for name, item in baseline["test"].items():
        path = LOCAL / item["prediction_file"]
        approved.require(
            file_sha256(path) == item["prediction_sha256"], "Baseline score seal differs"
        )
        with np.load(path, allow_pickle=False) as data:
            approved.require(
                np.array_equal(data["ids"], split["membership"]["test"]),
                "Test score alignment differs",
            )
            metrics, curve = score_metrics(data["labels"], data["scores"])
            approved.require(metrics == item["metrics"], "Recomputed baseline metrics differ")
            if name not in {"majority", "class_prior"}:
                curves[name.replace("_", " ")] = curve
    for item in quarantine["cnn"].values():
        path = LOCAL / item["prediction_file"]
        approved.require(file_sha256(path) == item["prediction_sha256"], "Quarantine seal differs")
        with np.load(path, allow_pickle=False) as data:
            approved.require(
                np.array_equal(data["ids"], split["membership"]["quarantine"])
                and score_metrics(data["labels"], data["scores"])[0] == item["metrics"],
                "Quarantine predictions do not match separate membership and metrics",
            )
    with (PUBLIC / "baseline_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("model", "scope", *METRICS), lineterminator="\n")
        writer.writeheader()
        for name, item in baseline["test"].items():
            writer.writerow({"model": name, "scope": "phase08_follow_up_test", **item["metrics"]})
    render(PUBLIC, baseline, cnn, curves, sensitivity, collision, shift, quarantine)
    manifest = {
        "phase": "08",
        "scope": "classical follow-up, development sensitivity and separate quarantine",
        "rule": "score > 0.5",
        "seed": 42,
        "split_sha256": file_sha256(approved.SPLIT),
        "protocol_sha256": file_sha256(PROTOCOL),
        "phase07_manifest_sha256": file_sha256(PHASE07 / "evaluation_manifest.json"),
        "phase07_prediction_sha256": {
            k: r["prediction_sha256"]
            for k, r in approved.read(PHASE07 / "evaluation_manifest.json")["unique"].items()
        },
        "primary_prediction_sha256": {
            k: r["prediction_sha256"] for k, r in baseline["test"].items()
        },
        "quarantine_prediction_sha256": {
            k: r["prediction_sha256"] for k, r in quarantine["cnn"].items()
        },
        "aggregate_sha256": {name: file_sha256(PUBLIC / name) for name in AGGREGATES},
    }
    for key, entry in approved.read(PHASE07 / "evaluation_manifest.json")["unique"].items():
        approved.require(
            file_sha256(PRED07 / entry["prediction_file"]) == entry["prediction_sha256"],
            f"Frozen Phase 07 prediction changed: {key}",
        )
    approved.write(PUBLIC / "evaluation_manifest.json", manifest)
    verify(PUBLIC)


def verify(directory):
    expected = approved.read(directory / "evaluation_manifest.json")["aggregate_sha256"]
    approved.require(set(expected) == set(AGGREGATES), "Phase 08 aggregate inventory differs")
    for name in AGGREGATES:
        approved.require(
            file_sha256(directory / name) == expected[name], f"Phase 08 checksum: {name}"
        )
    print("All Phase 08 aggregate SHA-256 digests match.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        assemble()
