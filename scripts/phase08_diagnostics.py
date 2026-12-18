"""Descriptive partition, collision and quarantine diagnostics for Phase 08."""

import argparse
import os
from collections import Counter
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts import evaluate_phase07 as approved
from scripts.phase08_baselines import (
    CHECKOUT,
    LOCAL,
    PHASE07,
    PRED07,
    PUBLIC,
    load_selected,
    memory,
    scores,
)
from scripts.phase08_sensitivity import collision_counts, metadata, row_keys, sparse_rows
from scripts.report_phase07 import decisions, score_metrics
from src.data.loader import file_sha256
from src.features.oov_protocol import FEATURE_ROOT
from src.features.vocabulary import Vocabulary
from src.training.batch_loader import BatchLoader
from src.training.portable_data import TRACKS

PARTS = ("train", "validation", "test")
DENSITY_BINS = np.array([0, 1, 6, 21, 41, 81, 161, 321, 641, 34001])
LENGTH_BINS = np.array([0, 32, 64, 128, 256, 512, 1024, 2048, 4096, np.inf])


def summary(values):
    q = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        "n": len(values),
        "q1": float(q[0]),
        "median": float(q[1]),
        "q3": float(q[2]),
        "mean": float(values.mean()),
    }


def class_summary(values, labels):
    return {
        "all": summary(values),
        "normal": summary(values[labels == 0]),
        "anomalous": summary(values[labels == 1]),
    }


def jsd(count_a, count_b):
    p, q = count_a / count_a.sum(), count_b / count_b.sum()
    middle = (p + q) / 2
    return float(sum(np.sum(v[v > 0] * np.log2(v[v > 0] / middle[v > 0])) for v in (p, q)) / 2)


def subgroup(labels, p, mask):
    y = labels[mask]
    pred = decisions(p[mask])
    normal = y == 0
    anomalous = y == 1
    return {
        "requests": len(y),
        "normal": int(normal.sum()),
        "anomalous": int(anomalous.sum()),
        "errors": int(np.count_nonzero(pred != y)),
        "false_positives": int(np.count_nonzero(pred & normal)),
        "false_negatives": int(np.count_nonzero(~pred & anomalous)),
        "fpr": float(pred[normal].mean()) if normal.any() else None,
        "fnr": float((~pred[anomalous]).mean()) if anomalous.any() else None,
        "error_rate": float((pred != y).mean()) if len(y) else None,
    }


def frozen_predictions(manifest, directory, ids, labels):
    result = {}
    for key, entry in manifest.items():
        path = directory / entry["prediction_file"]
        approved.require(file_sha256(path) == entry["prediction_sha256"], "Prediction seal differs")
        with np.load(path, allow_pickle=False) as data:
            approved.require(
                np.array_equal(ids, data["ids"]) and np.array_equal(labels, data["labels"]),
                "Prediction alignment differs",
            )
            result[key] = data["scores"]
    return result


def group_interval(groups, labels, baseline, cnn):
    _, index = np.unique(groups, return_inverse=True)
    counts = np.bincount(index)
    diff = (decisions(baseline) == labels).astype(int) - (decisions(cnn) == labels).astype(int)
    deltas = np.bincount(index, weights=diff)
    rng = np.random.default_rng(42)
    values = []
    for _ in range(500):
        selected = rng.integers(len(counts), size=len(counts))
        values.append(100 * deltas[selected].sum() / counts[selected].sum())
    return {
        "groups": len(counts),
        "replicates": 500,
        "seed": 42,
        "accuracy_delta_pp": float(100 * diff.mean()),
        "percentile_95_pp": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def descriptive():
    from scipy.sparse import vstack

    split = approved.read(approved.SPLIT)
    meta = {part: metadata(split, part) for part in PARTS}
    held = meta["test"]
    baseline = approved.read(PUBLIC / "baseline_metrics.json")
    frozen = approved.read(PHASE07 / "evaluation_manifest.json")
    cnn_scores = frozen_predictions(frozen["unique"], PRED07, held["ids"], held["labels"])
    baseline_scores = frozen_predictions(baseline["test"], LOCAL, held["ids"], held["labels"])
    vocab = Vocabulary.load(FEATURE_ROOT / "local/run-a/vocabulary.json").index()
    oov = {}
    method = {}
    for part, data in meta.items():
        oov[part] = {}
        method[part] = {}
        for label in (0, 1):
            use = [
                tokens
                for tokens, y in zip(data["tokens"], data["labels"], strict=True)
                if y == label
            ]
            total = sum(len(tokens) for tokens in use)
            missing = sum(token not in vocab for tokens in use for token in tokens)
            oov[part][str(label)] = {
                "tokens": total,
                "oov": missing,
                "coverage": 1 - missing / total,
            }
            method[part][str(label)] = dict(
                Counter(np.asarray(data["methods"])[data["labels"] == label])
            )
    dist = {
        "estimator": "empirical JS divergence, base 2, no smoothing; raw feature incidence",
        "scope": "test diagnostics post hoc only",
        "active_cell_bin_edges": DENSITY_BINS.tolist(),
        "length_bin_edges": [*LENGTH_BINS[:-1].tolist(), "infinity"],
        "train_only_dictionary_coverage": oov,
        "http_method_counts_by_label": method,
        "tokens": {
            part: class_summary(np.array([len(t) for t in entry["tokens"]]), entry["labels"])
            for part, entry in meta.items()
        },
        "target_plus_body_bytes": {
            part: class_summary(entry["lengths"], entry["labels"]) for part, entry in meta.items()
        },
        "class_counts": {
            part: {str(y): int((entry["labels"] == y).sum()) for y in (0, 1)}
            for part, entry in meta.items()
        },
        "tracks": {},
    }
    collisions = {
        "scope": "post-hoc independent-test association",
        "tracks": {},
        "paired_intervals": {},
    }
    for track in TRACKS:
        matrices = {part: sparse_rows(split, track, part) for part in PARTS}
        reference = set(row_keys(matrices["train"])) | set(row_keys(matrices["validation"]))
        mask = np.array([k in reference for k in row_keys(matrices["test"])])
        approved.require(
            int(mask.sum()) == {"A": 5073, "D": 0}[track], "Known matrix matches differ"
        )
        primary = vstack(list(matrices.values()), format="csr")
        partition_keys = {p: set(row_keys(x)) for p, x in matrices.items()}
        collisions["tracks"][track] = {
            "partitions": {
                part: collision_counts(x, meta[part]["labels"], reference if part == "test" else ())
                for part, x in matrices.items()
            },
            "pooled_primary_representation_only": collision_counts(
                primary, np.concatenate([meta[part]["labels"] for part in PARTS])
            ),
            "distinct_rows_shared": {
                f"{a}__{b}": len(partition_keys[a] & partition_keys[b])
                for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
            },
            "frozen_cnn_errors": {},
        }
        active = {part: np.diff(x.indptr) for part, x in matrices.items()}
        h = {part: np.histogram(n, bins=DENSITY_BINS)[0] for part, n in active.items()}
        occurrences = {
            part: np.bincount(x.indices, minlength=34000) for part, x in matrices.items()
        }
        dist["tracks"][track] = {
            "active_cells": {
                part: class_summary(n, meta[part]["labels"]) for part, n in active.items()
            },
            "density_counts": {part: counts.tolist() for part, counts in h.items()},
            "js_density_vs_train": {part: jsd(h["train"], h[part]) for part in PARTS[1:]},
            "js_feature_incidence_vs_train": {
                part: jsd(occurrences["train"], occurrences[part]) for part in PARTS[1:]
            },
        }
        for key, p in cnn_scores.items():
            if not key.startswith(track + "-"):
                continue
            collisions["tracks"][track]["frozen_cnn_errors"][key] = {
                "development_matrix_match": subgroup(held["labels"], p, mask),
                "other": subgroup(held["labels"], p, ~mask),
                "density_bins": [
                    subgroup(held["labels"], p, (active["test"] >= low) & (active["test"] < high))
                    for low, high in zip(DENSITY_BINS[:-1], DENSITY_BINS[1:], strict=True)
                ],
                "length_bins": [
                    subgroup(held["labels"], p, (held["lengths"] >= low) & (held["lengths"] < high))
                    for low, high in zip(LENGTH_BINS[:-1], LENGTH_BINS[1:], strict=True)
                ],
            }
        for family in ("logistic", "forest"):
            for epoch in (200, 400):
                key = f"{track}_{family}__vs__{track}-{epoch}"
                collisions["paired_intervals"][key] = group_interval(
                    held["groups"],
                    held["labels"],
                    baseline_scores[f"{track}_{family}"],
                    cnn_scores[f"{track}-{epoch}"],
                )
    approved.write(PUBLIC / "collision_analysis.json", collisions)
    approved.write(PUBLIC / "distribution_shift.json", dist)
    print("Wrote shift, collision and paired protected-group diagnostics.")


def quarantine():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    output = PUBLIC / "quarantine_analysis.json"
    approved.require(not output.exists(), "Quarantine evaluation already exists")
    selection, models = load_selected()
    split = approved.read(approved.SPLIT)
    q = metadata(split, "quarantine")
    counts = Counter(q["labels"])
    groups = {}
    for key, label in zip(q["groups"], q["labels"], strict=True):
        groups.setdefault(key, Counter())[label] += 1
    approved.require(
        counts == {0: 3025, 1: 159}
        and len(groups) == 27
        and all(len(group) == 2 for group in groups.values()),
        "Quarantine structure differs",
    )
    checkpoint_map, roles = approved.resolve(
        approved.read(CHECKOUT / "final_checkpoint_selection.json")
    )
    result = {
        "scope": "separate mixed-label stress diagnostic; no primary test rows",
        "support": {"normal": counts[0], "anomalous": counts[1], "requests": len(q["ids"])},
        "protected_groups": len(groups),
        "protected_group_sizes": sorted(sum(count.values()) for count in groups.values()),
        "protected_group_class_counts": sorted([count[0], count[1]] for count in groups.values()),
        "errors_if_only_normalized_identity_is_available": sum(
            min(c.values()) for c in groups.values()
        ),
        "representation": {},
        "cnn": {},
        "baselines": {},
        "cnn_role_aliases": roles,
        "development_sensitivity_sha256": file_sha256(PUBLIC / "feature_sensitivity.json"),
    }
    for track in TRACKS:
        x = sparse_rows(split, track, "quarantine")
        rep = collision_counts(x, q["labels"])
        rep["minimum_deterministic_error_rate"] = rep["minimum_deterministic_errors"] / len(
            q["ids"]
        )
        result["representation"][track] = rep
        for key, model in models.items():
            if key.startswith(track):
                start = perf_counter()
                p = scores(model, x)
                result["baselines"][key] = {
                    "metrics": score_metrics(q["labels"], p)[0],
                    "inference_seconds": perf_counter() - start,
                }
        data = SimpleNamespace(
            partition="quarantine",
            offsets=x.indptr,
            positions=x.indices,
            sample_ids=q["ids"],
            labels=q["labels"],
        )
        batch = BatchLoader(data, 32, seed=42)
        for key, seal in checkpoint_map.items():
            if not key.startswith(track + "-"):
                continue
            import tensorflow as tf

            tf.keras.backend.clear_session()
            model, predict = approved.model_runner(seal)
            start = perf_counter()
            p, weights = approved.predict_read_only(model, batch, predict, q["ids"], q["labels"])
            elapsed = perf_counter() - start
            path = LOCAL / f"quarantine_{key}.npz"
            with path.open("xb") as file:
                np.savez_compressed(file, ids=q["ids"], labels=q["labels"], scores=p)
            result["cnn"][key] = {
                "metrics": score_metrics(q["labels"], p)[0],
                "inference_seconds": elapsed,
                "weights_sha256": weights,
                "prediction_file": path.name,
                "prediction_sha256": file_sha256(path),
                "checkpoint_sha256": seal["sha256"],
                **memory(),
            }
            print(f"{key}: verified quarantine-only inference on {len(p)} requests.", flush=True)
    for name, value in (("majority", 0), ("class_prior", selection["training_prior"])):
        result["baselines"][name] = {
            "metrics": score_metrics(q["labels"], np.full(len(q["labels"]), value))[0]
        }
    approved.write(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("descriptive", "quarantine"))
    {"descriptive": descriptive, "quarantine": quarantine}[parser.parse_args().stage]()
