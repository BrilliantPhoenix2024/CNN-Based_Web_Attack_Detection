"""Measure bounded CPU demo inference or verify the sealed demonstration manifest."""

import argparse
import hashlib
import json
import os
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from src.data.loader import file_sha256
from src.models import inference
from src.models.demo_examples import EXAMPLES
from src.models.inference import MAX_BYTES, Inference, InputError, classify
from src.models.inference_registry import DEFAULT, SEALS, THRESHOLD, Registry
from src.training.audit_artifacts import write_audit_json
from src.training.benchmark_hardware import available_ram, cpu_inventory

MANIFEST = Path("artifacts/evaluation/phase09/demo_manifest.json")


def configuration(registry):
    return {
        "models": {
            model.identifier: {
                "family": model.family,
                "encoder": model.track,
                "epoch": model.epoch,
                "artifact": model.artifact.as_posix(),
                "sha256": model.sha256,
                "encoder_sha256": model.encoder_sha256,
                "metrics": model.metrics_path.as_posix(),
                "parameters": model.parameters,
                "roles": list(model.roles),
            }
            for model in registry.models.values()
        },
        "role_aliases": registry.roles,
        "evaluations": {path.as_posix(): digest for path, digest in SEALS.items()},
        "configuration": {
            "device": "CPU",
            "threshold": THRESHOLD,
            "rule": "score > 0.5",
            "labels": {"0": "Normal", "1": "Anomalous"},
            "maximum_input_bytes": MAX_BYTES,
            "default": DEFAULT,
            "model_cache_capacity": 1,
        },
        "synthetic_examples": {
            key: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for key, (_, text) in EXAMPLES.items()
        },
    }


def measure(registry):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import joblib
    import tensorflow as tf

    from src.models.resources import host_memory, process_memory
    from src.training.smoke import tensor_fingerprint

    def state(model, family):
        if family == "cnn":
            assert getattr(model, "optimizer", None) is None
            return tensor_fingerprint(model.get_weights())
        return joblib.hash(model)

    loaded = {}
    load = inference.load_estimator

    def remember_state(path, spec, model_sha, root):
        model = load(path, spec, model_sha, root)
        loaded[spec.identifier] = state(model, spec.family)
        return model

    service = Inference(registry)
    evidence = {}
    resources = {
        "host_memory_bytes": host_memory(),
        "available_ram_bytes": available_ram(),
        "cpu": cpu_inventory(),
        "logical_cpu_count": os.cpu_count(),
        "tensorflow_visible_gpus": len(tf.config.list_physical_devices("GPU")),
    }
    with (
        patch.object(inference, "load_estimator", remember_state),
        patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")),
        patch("socket.getaddrinfo", side_effect=AssertionError("Unexpected name resolution")),
    ):
        for identifier in registry.models:
            example = "browse" if registry.select(identifier).family == "cnn" else "form"
            capture = EXAMPLES[example][1]
            before = process_memory()
            first = service.analyze(identifier, capture)
            after = process_memory()
            _, _, model = service._active
            family = registry.select(identifier).family
            assert loaded[identifier] == state(model, family)
            repeat = service.analyze(identifier, capture)
            assert loaded[identifier] == state(model, family)
            assert first.anomaly_score == repeat.anomaly_score
            evidence[identifier] = {
                "example": example,
                "first": asdict(first),
                "warm_inference_ms": repeat.milliseconds["inference"],
                "process_memory_before_bytes": before,
                "process_memory_after_bytes": after,
                "cold_and_warm_predictions_preserved_model_state": True,
            }
            del model
        extra = {
            key: asdict(service.analyze("D_forest", text))
            for key, (_, text) in EXAMPLES.items()
            if key not in {"empty", "malformed"}
        }
        invalid = {}
        for key in ("empty", "malformed"):
            try:
                service.analyze("D_forest", EXAMPLES[key][1])
            except InputError as exc:
                invalid[key] = str(exc)
            else:
                raise AssertionError(f"Invalid example succeeded: {key}")
    return {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {
                key: version(key)
                for key in ("tensorflow", "keras", "numpy", "scipy", "scikit-learn", "streamlit")
            },
        },
        "resources": resources,
        "results": evidence,
        "extra_examples": extra,
        "invalid_examples": invalid,
    }


def verify(manifest, registry):
    raw = manifest.read_bytes()
    data = json.loads(raw)
    if raw != (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"):
        raise ValueError("Manifest is not canonical UTF-8/LF")
    for key, value in configuration(registry).items():
        if data[key] != value:
            raise ValueError(f"Demonstration manifest differs: {key}")
    if set(data["results"]) != set(registry.models):
        raise ValueError("Demonstration result inventory differs")
    for identifier, result in data["results"].items():
        model = registry.select(identifier)
        observation = result["first"]
        if (
            observation["model"] != identifier
            or observation["model_sha256"] != model.sha256
            or observation["features"]["encoder_sha256"] != model.encoder_sha256
            or observation["threshold"] != THRESHOLD
            or observation["predicted_class"] != classify(observation["anomaly_score"])
            or result["example"] not in EXAMPLES
        ):
            raise ValueError(f"Demonstration result provenance differs: {identifier}")
        registry.artifact(identifier)
    return file_sha256(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--measure", type=Path, help="New output path for the bounded synthetic run")
    args = parser.parse_args()
    registry = Registry()
    if args.measure:
        if args.measure.exists():
            parser.error("Choose a new path to preserve existing results")
        data = {**configuration(registry), **measure(registry)}
        args.measure.parent.mkdir(parents=True, exist_ok=True)
        write_audit_json(args.measure, data)
    path = args.measure or MANIFEST
    digest = verify(path, registry)
    if args.verify and path.with_name("checksums.sha256").read_bytes() != (
        f"{digest}  {path.name}\n".encode("ascii")
    ):
        raise ValueError("Published demonstration SHA-256 differs")
    print(f"{digest}  {path.as_posix()}")


if __name__ == "__main__":
    main()
