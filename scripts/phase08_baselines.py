"""Frozen sparse classical baselines for the post-Phase-07 follow-up."""

import argparse
import os
import warnings
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import evaluate_phase07 as approved
from scripts.report_phase07 import decisions, paired, score_metrics
from src.data.loader import file_sha256
from src.training.audit_artifacts import audit_representations
from src.training.portable_data import TRACKS, load_partition

PUBLIC = Path("artifacts/evaluation/phase08")
LOCAL = Path("artifacts/evaluation/local/phase08")
PROTOCOL = PUBLIC / "experimental_protocol.json"
DEV = ("train", "validation")
CHECKOUT = Path("artifacts/evaluation/local/phase07c-canonical-inputs")
PHASE07 = Path("artifacts/evaluation/phase07")
PRED07 = Path("artifacts/evaluation/local/phase07")
SEED = 42
SEEDS = (42, 43, 44)
GRIDS = {
    "logistic": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "forest": [
        {"n_estimators": trees, "max_depth": depth, "min_samples_leaf": leaf}
        for trees, depth, leaf in product((24, 40), (8, 12), (8, 16))
        if (trees, depth, leaf) in {(24, 8, 16), (40, 8, 8), (40, 12, 8)}
    ],
}
METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "fpr",
    "fnr",
    "mcc",
    "roc_auc",
    "average_precision",
    "pr_auc",
    "log_loss",
    "tp",
    "tn",
    "fp",
    "fn",
    "normal",
    "anomalous",
    "requests",
)


def freeze():
    from importlib.metadata import version

    PUBLIC.mkdir(parents=True, exist_ok=True)
    split = approved.read(approved.SPLIT)
    selection = CHECKOUT / "final_checkpoint_selection.json"
    audit_representations(selection)
    lineage = approved.read(selection)["input_lineage"]
    require_frozen_split(split)
    spec = {
        "version": 1,
        "type": "post-Phase-07 follow-up; known CNN test results are descriptive references",
        "selection": "maximum validation balanced accuracy, earliest grid entry on ties",
        "rule": "score > 0.5",
        "positive": 1,
        "seed": SEED,
        "development_repeat_seeds": list(SEEDS),
        "partition_counts": approved.COUNTS,
        "test_support": approved.TEST_COUNTS,
        "lineage": lineage,
        "corpus_sha256": split["corpus_sha256"],
        "phase07_manifest_sha256": file_sha256(PHASE07 / "evaluation_manifest.json"),
        "representations": {
            track: {"format": "binary CSR, row-major flattening", "dimensions": 34000}
            for track in TRACKS
        },
        "dummy": ["majority hard score", "training anomaly prior score"],
        "logistic": {"solver": "liblinear", "max_iter": 200, "grid": GRIDS["logistic"]},
        "forest": {"n_jobs": 1, "grid": GRIDS["forest"]},
        "metrics": list(METRICS),
        "sensitivity": {
            "partitions": ["train", "validation", "quarantine"],
            "probe": "fixed logistic C=1",
            "ablation": ["A OOV dropped", "D 17000 buckets", "D counts"],
            "nested_quarantine": "whole protected groups, deterministic seed 42, half fit",
            "method_feature": "training-only one-hot block",
            "isolation": "exclude whole groups overlapping test on A or D using prior projection",
            "eval_collision_policy": "exclude whole evaluation groups matching any sensitivity fit",
        },
        "software": {k: version(k) for k in ("numpy", "scipy", "scikit-learn")},
    }
    if PROTOCOL.exists():
        approved.require(approved.read(PROTOCOL) == spec, "Frozen protocol differs")
    else:
        approved.write(PROTOCOL, spec)
    return spec


def require_frozen_split(split):
    membership = split["membership"]
    ids = [sample for rows in membership.values() for sample in rows]
    approved.require(
        file_sha256(approved.SPLIT) == approved.SPLIT_SHA256
        and {k: len(v) for k, v in membership.items()} == approved.COUNTS
        and len(set(ids)) == len(ids) == 61065,
        "Frozen split changed",
    )


def csr(offsets, positions, width=34000, values=None):
    from scipy.sparse import csr_matrix

    if values is None:
        values = np.ones(len(positions), dtype=np.float32)
    return csr_matrix(
        (values, positions.astype(np.int32), offsets.astype(np.int32)),
        shape=(len(offsets) - 1, width),
        dtype=np.float32,
    )


def dev_rows(track, part):
    approved.require(part in DEV, "Training and selection are development-only")
    data = load_partition(approved.BUNDLE, track, part)
    return csr(data.offsets, data.positions), data.labels.astype(np.uint8)


def scores(model, x):
    approved.require(np.array_equal(model.classes_, [0, 1]), "Anomaly class mapping differs")
    p = model.predict_proba(x)[:, 1]
    approved.require(
        p.shape == (x.shape[0],) and np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)),
        "Unaligned or invalid probabilities",
    )
    return p


def estimator(family, parameters, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    if family == "logistic":
        return LogisticRegression(solver="liblinear", max_iter=200, random_state=seed, **parameters)
    if family == "forest":
        return RandomForestClassifier(random_state=seed, n_jobs=1, **parameters)
    raise ValueError(f"Unknown model family: {family}")


def fit(family, config, x, y, seed=SEED):
    from threadpoolctl import threadpool_limits

    start = perf_counter()
    model = estimator(family, config, seed)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y)
    return model, {
        "fit_seconds": perf_counter() - start,
        "warnings": [f"{w.category.__name__}: {w.message}" for w in caught],
    }


def memory():
    from src.models.resources import process_memory

    return process_memory()


def benchmark():
    from src.models.resources import host_memory

    freeze()
    LOCAL.mkdir(parents=True, exist_ok=True)
    x, y = dev_rows("D", "train")
    rng = np.random.default_rng(SEED)
    subset = np.sort(rng.choice(len(y), size=2048, replace=False))
    result = {
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER", "unavailable"),
        "logical_cpu_count": os.cpu_count(),
        "host_memory_bytes": host_memory(),
        "train_only_rows": len(subset),
        "train_sparse_bytes": x.data.nbytes + x.indices.nbytes + x.indptr.nbytes,
        "train_dense_float32_bytes": x.shape[0] * x.shape[1] * 4,
        "families": {},
    }
    for family, grid in GRIDS.items():
        model, fit_record = fit(family, grid[-1], x[subset], y[subset])
        start = perf_counter()
        scores(model, x[subset])
        result["families"][family] = {
            **fit_record,
            "prediction_seconds": perf_counter() - start,
            **memory(),
        }
    approved.write(LOCAL / "benchmark.json", result)
    print(result, flush=True)


def choose(candidates):
    approved.require(candidates, "No development candidates")
    approved.require(
        all(row["partition"] == "validation" for row in candidates),
        "Only validation scores can select a model",
    )
    return max(
        range(len(candidates)), key=lambda index: candidates[index]["metrics"]["balanced_accuracy"]
    )


def develop():
    import joblib

    freeze()
    bench = approved.read(LOCAL / "benchmark.json")
    projection = sum(
        2 * len(GRIDS[f]) * row["fit_seconds"] * approved.COUNTS["train"] / bench["train_only_rows"]
        for f, row in bench["families"].items()
    )
    approved.require(
        projection < 1200
        and max(row["peak_rss_bytes"] for row in bench["families"].values())
        < bench["host_memory_bytes"] / 2,
        "Local baseline resource projection exceeds the bounded plan",
    )
    approved.require(not (LOCAL / "selection.json").exists(), "Selection is already frozen")
    evidence = {
        "protocol_sha256": file_sha256(PROTOCOL),
        "predicted_grid_seconds": projection,
        "benchmark": bench,
        "selected": {},
    }
    for track in TRACKS:
        train, yt = dev_rows(track, "train")
        validation, yv = dev_rows(track, "validation")
        for family, grid in GRIDS.items():
            name = f"{track}_{family}"
            records, models = [], []
            for config in grid:
                model, observed = fit(family, config, train, yt)
                validation_metrics = score_metrics(yv, scores(model, validation))[0]
                records.append(
                    {
                        "configuration": config,
                        "partition": "validation",
                        "metrics": validation_metrics,
                        **observed,
                    }
                )
                models.append(model)
            winner = choose(records)
            selected = models[winner]
            filename = LOCAL / f"{name}.joblib"
            joblib.dump(selected, filename, compress=3)
            repeats = []
            for seed in SEEDS:
                if seed == SEED:
                    repeats.append({"seed": seed, **records[winner]})
                else:
                    replica, observed = fit(family, grid[winner], train, yt, seed)
                    repeats.append(
                        {
                            "seed": seed,
                            "metrics": score_metrics(yv, scores(replica, validation))[0],
                            **observed,
                        }
                    )
            evidence["selected"][name] = {
                "track": track,
                "family": family,
                "grid_index": winner,
                "candidates": records,
                "validation_seed_repeats": repeats,
                "file": filename.name,
                "sha256": file_sha256(filename),
                "bytes": filename.stat().st_size,
                "memory": memory(),
            }
            print(f"{name}: selected {grid[winner]} on validation only.", flush=True)
    evidence["training_prior"] = float(yt.mean())
    approved.write(LOCAL / "selection.json", evidence)


def load_selected():
    import joblib

    freeze()
    selection = approved.read(LOCAL / "selection.json")
    approved.require(
        selection["protocol_sha256"] == file_sha256(PROTOCOL),
        "Selected models differ from the frozen protocol",
    )
    expected = {f"{t}_{f}" for t in TRACKS for f in GRIDS}
    approved.require(set(selection["selected"]) == expected, "Unexpected selected model inventory")
    for key, row in selection["selected"].items():
        approved.require(
            row["file"] == f"{key}.joblib"
            and choose(row["candidates"]) == row["grid_index"]
            and file_sha256(LOCAL / row["file"]) == row["sha256"],
            "Selected model or validation provenance differs",
        )
    return selection, {
        key: joblib.load(LOCAL / row["file"]) for key, row in selection["selected"].items()
    }


def evaluate():
    selection, models = load_selected()
    approved.require(
        (PUBLIC / "feature_sensitivity.json").is_file(),
        "Complete and freeze development sensitivity before primary baseline evaluation",
    )
    approved.require(
        not (PUBLIC / "baseline_metrics.json").exists(),
        "Primary baseline predictions have already been evaluated",
    )
    split = approved.read(approved.SPLIT)
    require_frozen_split(split)
    output = {"selection": selection, "test": {}, "comparisons_vs_frozen_cnn": {}}
    ids = np.asarray(split["membership"]["test"])
    by_track = {}
    manifest = approved.read(PHASE07 / "evaluation_manifest.json")
    for track in TRACKS:
        held, sparse_hash = approved.load_test(split, track)
        approved.require(np.array_equal(ids, held.sample_ids), "Frozen order differs")
        x = csr(held.offsets, held.positions)
        by_track[track] = sparse_hash
        for key in (name for name in models if name.startswith(track)):
            start = perf_counter()
            p = scores(models[key], x)
            elapsed = perf_counter() - start
            record_prediction(output, key, ids, held.labels, p, elapsed)
        labels = held.labels

    for name, value in (("majority", 0.0), ("class_prior", selection["training_prior"])):
        start = perf_counter()
        p = np.full(len(ids), value)
        record_prediction(output, name, ids, labels, p, perf_counter() - start)
    output["test_sparse_sha256"] = by_track
    for name, item in output["test"].items():
        with np.load(LOCAL / item["prediction_file"], allow_pickle=False) as b:
            baseline = b["scores"]
        output["comparisons_vs_frozen_cnn"][name] = {}
        for checkpoint, record in manifest["unique"].items():
            path = PRED07 / record["prediction_file"]
            approved.require(
                file_sha256(path) == record["prediction_sha256"], "CNN score seal differs"
            )
            with np.load(path, allow_pickle=False) as c:
                approved.require(
                    np.array_equal(c["ids"], ids) and np.array_equal(c["labels"], labels),
                    "CNN alignment differs",
                )
                output["comparisons_vs_frozen_cnn"][name][checkpoint] = {
                    **paired(labels, c["scores"], baseline),
                    "baseline_minus_cnn_accuracy_pp": float(
                        100
                        * np.mean(
                            (decisions(baseline) == labels).astype(int)
                            - (decisions(c["scores"]) == labels).astype(int)
                        )
                    ),
                }
    approved.write(PUBLIC / "baseline_metrics.json", output)


def record_prediction(output, name, ids, labels, p, elapsed):
    metrics = score_metrics(labels, p)[0]
    approved.require(
        metrics["requests"] == approved.COUNTS["test"]
        and metrics["normal"] == approved.TEST_COUNTS["0"]
        and metrics["anomalous"] == approved.TEST_COUNTS["1"],
        "Wrong test support",
    )
    filename = LOCAL / f"{name}_test.npz"
    with filename.open("xb") as stream:
        np.savez_compressed(stream, ids=ids, labels=labels, scores=p)
    output["test"][name] = {
        "metrics": metrics,
        "prediction_file": filename.name,
        "prediction_sha256": file_sha256(filename),
        "inference_seconds": elapsed,
        **memory(),
    }
    print(f"{name}: verified {len(ids)} ordered test predictions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("benchmark", "develop", "evaluate"))
    {"benchmark": benchmark, "develop": develop, "evaluate": evaluate}[parser.parse_args().stage]()
