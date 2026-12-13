"""Run a verified GPU experiment or a strictly bounded local smoke test."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import yaml

from src.models.configuration import load_cnn_configuration
from src.training.batch_loader import BatchLoader, balanced_subset
from src.training.portable_data import MODEL_SHA256, TRACKS, load_partition, verify_development
from src.training.run_store import RunStore, run_lock, write_json
from src.training.runtime import verify_environment


def train(args) -> None:
    if args.local_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if args.verify_only:
        print(json.dumps(verify_environment(require_gpu=not args.local_smoke), indent=2))
        return
    if args.bundle is None or args.output is None or args.track is None:
        raise ValueError("--bundle, --track and --output are required for training")
    if args.full and (args.local_smoke or not args.allow_full):
        raise ValueError("Full trajectories require a verified GPU and --allow-full")
    if args.output.resolve().is_relative_to(args.bundle.resolve()):
        raise ValueError("Run output must be outside of the sealed bundle")
    manifest = verify_development(args.bundle)
    config = load_cnn_configuration(args.bundle / "configs/cnn.yaml")
    if config.fingerprint != MODEL_SHA256:
        raise ValueError("CNN configuration differs from the approved fingerprint")
    epochs = 2 if args.local_smoke else 5
    budgets = [epochs]
    if args.full:
        approved = yaml.safe_load(
            (args.bundle / f"configs/experiment_{args.track.lower()}_400.yaml").read_bytes()
        )
        if (
            approved["track"] != args.track
            or approved["trajectory_epochs"] != 400
            or approved["preserved_checkpoints"] != [200, 400]
            or approved["split_manifest_sha256"] != manifest["metadata"]["split_sha256"]
            or approved["selection_metric"] != "val_accuracy"
            or approved["selection_tie_break"] != "earliest_epoch"
            or approved["threshold"] != config.threshold
        ):
            raise ValueError("Invalid full experiment configuration")
        epochs, budgets = approved["trajectory_epochs"], approved["preserved_checkpoints"]
    target = epochs if args.until_epoch is None else args.until_epoch
    if not 1 <= target <= epochs:
        raise ValueError(f"Epoch target must be within 1–{epochs}")
    runtime = verify_environment(require_gpu=not args.local_smoke)
    from src.models.model_factory import build_model, load_model
    from src.models.resources import process_memory
    from src.training.smoke import tensor_fingerprint

    training = load_partition(args.bundle, args.track, "train")
    validation = load_partition(args.bundle, args.track, "validation")
    train_batches = BatchLoader(
        training,
        config.batch_size,
        seed=config.seed,
        shuffle=True,
        rows=balanced_subset(training, 20, config.seed) if args.local_smoke else None,
    )
    val_batches = BatchLoader(
        validation,
        config.batch_size,
        seed=config.seed,
        rows=balanced_subset(validation, 4, config.seed) if args.local_smoke else None,
    )
    identity = {
        "profile": "local-smoke" if args.local_smoke else "gpu",
        "track": args.track,
        "experiment": f"CNN-{args.track}-400" if args.full else f"Pilot-{args.track}",
        "bundle_manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
        "input_lineage": manifest["metadata"],
        "epochs": epochs,
        "budgets": budgets,
        "steps": len(train_batches),
        "validation_steps": len(val_batches),
        "train_rows": len(train_batches.rows),
        "validation_rows": len(val_batches.rows),
        "batch_size": config.batch_size,
        "optimizer": config.optimizer,
        "loss": config.loss,
        "threshold": config.threshold,
        "dtype": "float32",
        "learning_rate": config.learning_rate,
        "seed": config.seed,
    }
    with run_lock(args.output, args.recover_stale_lock):
        store = RunStore(args.output, identity)
        done = len(store.history)
        if target < done:
            raise ValueError(f"Run already has {done} committed epochs")
        write_json(args.output / f"runtime-from-{done:03d}.json", runtime)
        store.refresh_views()
        if target == done:
            print(f"{identity['experiment']} already reached epoch {target}")
            return
        initialization = args.output / "initialization.json"
        if done:
            if not initialization.is_file():
                raise ValueError("Missing initial weights identity")
            model = load_model(store.checkpoint(done))
        else:
            model = build_model(config)
            write_json(initialization, {"weights_sha256": tensor_fingerprint(model.get_weights())})
        if int(model.optimizer.iterations.numpy()) != done * len(train_batches):
            raise ValueError("Checkpoint optimizer state did not restore")
        for epoch in range(done, target):
            start = perf_counter()
            train_batches.set_epoch(epoch)
            train_metrics = run_batches(model, train_batches, model.train_on_batch)
            val_metrics = run_batches(model, val_batches, model.test_on_batch)
            metrics = train_metrics | {f"val_{key}": value for key, value in val_metrics.items()}
            metrics["seconds"] = perf_counter() - start
            store.commit(model, metrics, memory=process_memory())
            print(json.dumps({"epoch": epoch + 1, **metrics}), flush=True)


def run_batches(model, batches, step) -> dict:
    model.reset_metrics()
    for inputs, labels in batches:
        metrics = step(inputs, labels, return_dict=True)
        if not all(math.isfinite(float(value)) for value in metrics.values()):
            raise RuntimeError("Nonfinite training or validation metric")
    return {key: float(metrics[key]) for key in ("loss", "accuracy")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--track", choices=TRACKS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--until-epoch", type=int)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--allow-full", action="store_true")
    parser.add_argument("--recover-stale-lock", action="store_true")
    train(parser.parse_args())
