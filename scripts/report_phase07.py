"""Calculate development-frozen independent evaluation metrics and aggregate figures."""

import argparse
import csv
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.evaluate_phase07 import (
    COUNTS,
    OUTPUT,
    SELECTION,
    SPLIT,
    TEST_COUNTS,
    THRESHOLD,
    read,
    require,
    write,
)
from src.data.loader import file_sha256
from src.training.audit_artifacts import audit_representations, verify_selection_reference

PUBLIC = Path("artifacts/evaluation/phase07")
AGGREGATES = (
    "evaluation_metrics.csv",
    "evaluation_metrics.json",
    "error_analysis.json",
    "evaluation_figures.pdf",
)


def verify_aggregates(directory):
    expected = read(directory / "evaluation_manifest.json")["aggregate_sha256"]
    require(set(expected) == set(AGGREGATES), "Unexpected aggregate checksum inventory")
    for name in AGGREGATES:
        require(
            file_sha256(directory / name) == expected[name], f"Aggregate SHA-256 differs: {name}"
        )


def divide(a, b):
    return float(a / b) if b else None


def decisions(scores):
    """Match Keras BinaryAccuracy's strict comparison, including the 0.5 tie."""
    return np.asarray(scores) > THRESHOLD


def ranking(labels, scores):
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(scores) - 1]
    tp = np.cumsum(labels[order])[ends]
    fp = ends + 1 - tp
    recall = np.r_[0, tp / tp[-1]]
    fpr = np.r_[0, fp / fp[-1]]
    precision = np.r_[1, tp / (tp + fp)]
    return {
        "recall": recall,
        "fpr": fpr,
        "precision": precision,
        "roc_auc": float(np.trapezoid(recall, fpr)),
        "average_precision": float(np.sum(np.diff(recall) * precision[1:])),
        "pr_auc": float(np.trapezoid(precision, recall)),
    }


def score_metrics(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    require(
        labels.ndim == 1
        and scores.shape == labels.shape
        and set(labels) == {0, 1}
        and np.isfinite(scores).all()
        and np.all((0 <= scores) & (scores <= 1)),
        "Invalid labels or probabilities",
    )
    p = decisions(scores)
    n = len(labels)
    tn, fp, fn, tp = [int(x) for x in np.bincount(2 * labels.astype(int) + p, minlength=4)]
    positive = labels == 1
    require(
        (tn, fp, fn, tp)
        == (sum(~positive & ~p), sum(~positive & p), sum(positive & ~p), sum(positive & p))
        and tn + fp + fn + tp == n
        and tp + tn == np.count_nonzero(labels == p),
        "Confusion-matrix cross-check failed",
    )
    recall, specificity = divide(tp, tp + fn), divide(tn, tn + fp)
    curves = ranking(labels, scores)
    clipped = np.clip(scores, 1e-7, 1 - 1e-7)
    metrics = {
        "requests": n,
        "normal": tn + fp,
        "anomalous": tp + fn,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": divide(tp + tn, n),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": divide(tp, tp + fp),
        "recall": recall,
        "specificity": specificity,
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "fpr": divide(fp, fp + tn),
        "fnr": divide(fn, tp + fn),
        "mcc": divide(tp * tn - fp * fn, ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5),
        **{name: curves[name] for name in ("roc_auc", "average_precision", "pr_auc")},
        "log_loss": float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped))),
    }
    return metrics, curves


def histogram(values):
    counts, edges = np.histogram(values, bins=np.linspace(0.5, 1, 11))
    return {"counts": counts.tolist(), "edges": edges.tolist()}


def summaries(labels, scores, density, overlap):
    bad = decisions(scores) != labels
    confidence = np.maximum(scores, 1 - scores)
    return {
        "confidence": {
            "correct": histogram(confidence[~bad]),
            "incorrect": histogram(confidence[bad]),
        },
        "by_active_cells": {
            name: {
                "requests": int(mask.sum()),
                "errors": int((bad & mask).sum()),
                "error_rate": divide((bad & mask).sum(), mask.sum()),
            }
            for name, mask in {
                "0": density == 0,
                "1–5": (density >= 1) & (density <= 5),
                "6–20": (density >= 6) & (density <= 20),
                "21+": density >= 21,
            }.items()
        },
        "development_matrix_overlap": {
            name: {
                "requests": int(mask.sum()),
                "errors": int((bad & mask).sum()),
                "error_rate": divide((bad & mask).sum(), mask.sum()),
            }
            for name, mask in {"equal_to_development": overlap, "other": ~overlap}.items()
        },
        "median_active_cells": float(np.median(density)),
        "classification_threshold_ties": int(np.count_nonzero(scores == THRESHOLD)),
    }


def paired(labels, first, second):
    a, b = decisions(first), decisions(second)
    wrong_a, wrong_b = a != labels, b != labels
    return {
        "disagreement": int(np.count_nonzero(a != b)),
        "both_wrong": int(np.count_nonzero(wrong_a & wrong_b)),
        "only_first_wrong": int(np.count_nonzero(wrong_a & ~wrong_b)),
        "only_second_wrong": int(np.count_nonzero(~wrong_a & wrong_b)),
        "both_correct": int(np.count_nonzero(~wrong_a & ~wrong_b)),
    }


def verify_prediction(data, expected_ids, expected_labels):
    ids, labels, scores = (data[key] for key in ("ids", "labels", "scores"))
    require(
        np.array_equal(ids, expected_ids) and len(labels) == len(expected_ids),
        "Wrong prediction IDs or count",
    )
    require(
        expected_labels is None or np.array_equal(expected_labels, labels),
        "Labels differ across evaluations",
    )
    require(
        data["density"].shape == data["overlap"].shape == scores.shape,
        "Missing per-row diagnostics",
    )
    return labels, scores


def analyze(local, public):
    meta = read(local / "inference_manifest.json")
    selection = read(SELECTION)
    verify_selection_reference(SELECTION, meta["selection_manifest_sha256"])
    audit_path = SELECTION.with_name("segment_400_audit.json")
    audit_representations(audit_path)
    audit = read(audit_path)
    require(
        meta["partition"] == "test"
        and meta["partition_counts"] == COUNTS
        and meta["split_sha256"] == file_sha256(SPLIT)
        and meta["threshold"] == THRESHOLD,
        "Evaluation manifest does not match the approval",
    )
    ids = np.asarray(read(SPLIT)["membership"]["test"], dtype="<i8")
    require(
        hashlib.sha256(ids.tobytes()).hexdigest() == meta["frozen_ids_sha256"], "IDs seal differs"
    )
    expected = {}
    aliases = {}
    for track, roles in selection["tracks"].items():
        for role, checkpoint in roles.items():
            key = f"{track}-{checkpoint['epoch']}"
            expected[key] = checkpoint
            aliases[f"{track}_{role}"] = key
    require(
        meta["roles"] == aliases
        and set(meta["unique"]) == set(expected)
        and len(aliases) == 8
        and len(expected) == 6,
        "Checkpoint inventory differs",
    )
    results, curves, errors, scores, labels = {}, {}, {}, {}, None
    for key, entry in meta["unique"].items():
        require(
            all(entry[k] == v for k, v in expected[key].items()), "Checkpoint provenance differs"
        )
        path = local / entry["prediction_file"]
        require(
            path.name == f"{key}.npz" and file_sha256(path) == entry["prediction_sha256"],
            "Prediction SHA-256 differs",
        )
        with np.load(path, allow_pickle=False) as data:
            labels, p = verify_prediction(data, ids, labels)
            metrics, curves[key] = score_metrics(labels, p)
            require(
                metrics["requests"] == entry["rows"] == COUNTS["test"]
                and str(metrics["normal"]) == str(TEST_COUNTS["0"])
                and str(metrics["anomalous"]) == str(TEST_COUNTS["1"]),
                "Support differs",
            )
            track, epoch = key.split("-")
            metrics["development_validation_accuracy"] = audit["tracks"][track]["history"][
                int(epoch) - 1
            ]["val_accuracy"]
            results[key] = metrics
            scores[key] = p
            errors[key] = summaries(labels, p, data["density"], data["overlap"])
    comparisons = {}
    for first, second in combinations(aliases, 2):
        a, b = aliases[first], aliases[second]
        comparisons[f"{first}__vs__{second}"] = {
            "first_checkpoint": a,
            "second_checkpoint": b,
            "aliased": a == b,
            "second_minus_first_accuracy_pp": 100
            * (results[b]["accuracy"] - results[a]["accuracy"]),
            "second_minus_first_roc_auc": results[b]["roc_auc"] - results[a]["roc_auc"],
            **paired(labels, scores[a], scores[b]),
        }
    public.mkdir(parents=True, exist_ok=True)
    by_role = {role: {"checkpoint": key, **results[key]} for role, key in aliases.items()}
    write(public / "evaluation_metrics.json", {"unique": results, "roles": by_role})
    with (public / "evaluation_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["role", *next(iter(by_role.values()))]
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({"role": role, **row} for role, row in by_role.items())
    write(
        public / "error_analysis.json", {"unique": errors, "paired_role_comparisons": comparisons}
    )
    render(public, results, curves, errors, comparisons, labels.mean())
    meta["metrics_version"] = "phase07-v1"
    meta["metric_conventions"] = {
        "undefined_ratios": "null",
        "roc_auc": "trapezoidal ROC by distinct probability",
        "average_precision": "recall-step weighted precision",
        "pr_auc": "trapezoidal PR by distinct probability with origin recall=0 precision=1",
        "log_loss_clip": 1e-7,
        "uncertainty": "paired descriptive comparisons",
    }
    meta["aggregate_sha256"] = {name: file_sha256(public / name) for name in AGGREGATES}
    write(public / "evaluation_manifest.json", meta)
    verify_aggregates(public)
    return results


def render(output, results, curves, errors, comparisons, prevalence):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.titleweight": "bold"})
    keys = list(results)
    colors = dict(
        zip(keys, ("#0072B2", "#2B5783", "#56B4E9", "#D55E00", "#8B4500", "#E69F00"), strict=False)
    )
    with PdfPages(output / "evaluation_figures.pdf", metadata={"CreationDate": None}) as pdf:
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
        for ax, key in zip(axes.flat, keys, strict=True):
            m = results[key]
            matrix = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=10000)
            for i, row in enumerate(matrix):
                for j, value in enumerate(row):
                    ax.text(
                        j,
                        i,
                        f"{value:,}",
                        ha="center",
                        va="center",
                        color="white" if value > 5000 else "#222222",
                    )
            ax.set(
                title=key,
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["Normal", "Anomalous"],
                yticklabels=["Normal", "Anomalous"],
                xlabel="Predicted",
                ylabel="Observed",
            )
        fig.suptitle("Independent test confusion matrices")
        pdf.savefig(fig)
        plt.close(fig)
        fig, (roc, pr) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for key in keys:
            curve = curves[key]
            roc.plot(curve["fpr"], curve["recall"], label=key, color=colors[key])
            pr.plot(curve["recall"], curve["precision"], label=key, color=colors[key])
        roc.plot((0, 1), (0, 1), ":", color="gray")
        pr.axhline(prevalence, linestyle=":", color="gray")
        roc.set(title="ROC", xlabel="False positive rate", ylabel="True positive rate")
        pr.set(title="Precision–recall", xlabel="Recall", ylabel="Precision")
        pr.legend(frameon=False, ncol=2)
        pdf.savefig(fig)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(10, 8.5), layout="constrained")
        for ax, fields, title in (
            (
                axes[0, 0],
                ["accuracy", "balanced_accuracy", "f1", "roc_auc"],
                "Classification metrics",
            ),
            (axes[0, 1], ["fpr", "fnr"], "Class-specific error rates"),
            (
                axes[1, 0],
                ["development_validation_accuracy", "accuracy"],
                "Validation and test accuracy",
            ),
        ):
            x = np.arange(len(keys))
            width = 0.8 / len(fields)
            for i, field in enumerate(fields):
                ax.bar(
                    x + width * (i - (len(fields) - 1) / 2),
                    [100 * results[key][field] for key in keys],
                    width,
                    label=field.replace("_", " "),
                )
            ax.set(title=title, ylabel="Percent", xticks=x, xticklabels=keys)
            ax.legend(
                frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2
            )
        ax = axes[1, 1]
        for track in ("A", "D"):
            chosen = next(
                k for k in keys if k.startswith(track + "-") and not k.endswith(("200", "400"))
            )
            ax.plot(
                [200, 400],
                [100 * results[f"{track}-{e}"]["accuracy"] for e in (200, 400)],
                marker="o",
                label=f"{track} fixed",
                color=colors[f"{track}-200"],
            )
            ax.plot(
                [200, 400],
                [100 * results[chosen]["accuracy"]] * 2,
                linestyle="--",
                label=f"{track} validation-selected",
                color=colors[f"{track}-200"],
            )
        ax.set(
            title="Fixed and validation-selected budgets",
            xlabel="Budget (epochs)",
            ylabel="Test accuracy (%)",
            xticks=[200, 400],
        )
        ax.legend(
            frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2
        )
        pdf.savefig(fig)
        plt.close(fig)
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
        for key, ax in zip(keys, axes.flat, strict=True):
            for outcome, color in (("correct", "#0072B2"), ("incorrect", "#D55E00")):
                h = errors[key]["confidence"][outcome]
                ax.stairs(h["counts"], h["edges"], label=outcome, color=color)
            ax.set(
                title=key, xlabel="Predicted-class confidence", ylabel="Requests", yscale="symlog"
            )
        axes[0, 0].legend(frameon=False)
        fig.suptitle("Confidence by prediction correctness")
        pdf.savefig(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        pairs = [
            comparisons[f"A_{role}__vs__D_{role}"]
            for role in ("200_fixed_epoch", "400_fixed_epoch", "200_best_validation")
        ]
        bottom = np.zeros(3)
        for key, label in (
            ("both_wrong", "Both wrong"),
            ("only_first_wrong", "Only A wrong"),
            ("only_second_wrong", "Only D wrong"),
        ):
            values = [pair[key] for pair in pairs]
            ax.bar(
                ["Fixed 200", "Fixed 400", "Validation-selected"],
                values,
                bottom=bottom,
                label=label,
            )
            bottom += values
        ax.set(title="Shared and unique errors", ylabel="Requests")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=OUTPUT)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    parser.add_argument("--verify-aggregates", action="store_true")
    args = parser.parse_args()
    if args.verify_aggregates:
        verify_aggregates(args.public)
        print("All Phase 07 aggregate SHA-256 digests match.")
    else:
        analyze(args.local, args.public)
