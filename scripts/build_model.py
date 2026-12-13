"""Construct the approved architecture and measure its CPU resource envelope."""

import argparse
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data.loader import file_sha256
from src.features.dataset_pipeline import ROOT, write_json
from src.models.configuration import load_cnn_configuration
from src.models.model_factory import build_model
from src.models.resources import host_information, process_memory
from src.models.visualization import render_model_figures

CNN_CONFIG = ROOT / "configs/cnn.yaml"


def architecture_metadata(model, config) -> dict:
    layers = []
    for layer in model.layers:
        raw = layer.get_config()
        details = {
            key: raw[key]
            for key in (
                "filters",
                "kernel_size",
                "padding",
                "strides",
                "activation",
                "pool_size",
                "units",
                "rate",
            )
            if key in raw
        }
        labels = {
            "InputLayer": "Binary input",
            "Flatten": "Flatten",
            "MaxPooling2D": "Max pooling",
            "AveragePooling2D": "Average pooling",
            "GlobalAveragePooling2D": "Global average pooling",
        }
        display = labels.get(type(layer).__name__, type(layer).__name__)
        if isinstance(layer, tf.keras.layers.Conv2D):
            display = f"Conv2D {details['filters']} · {details['activation']}"
        if isinstance(layer, tf.keras.layers.Dense):
            display = f"Dense {details['units']} · {details['activation']}"
        spatial = details.get("kernel_size", details.get("pool_size"))
        if spatial:
            display += f" · {spatial[0]} × {spatial[1]}"
        layers.append(
            {
                "name": layer.name,
                "display": display,
                "type": type(layer).__name__,
                "output_shape": list(layer.output.shape),
                "parameters": layer.count_params(),
                "details": details,
            }
        )
    return {
        "architecture": model.name,
        "configuration": asdict(config),
        "configuration_sha256": config.fingerprint,
        "input_shape": list(model.input_shape),
        "output_shape": list(model.output_shape),
        "trainable_parameters": sum(np.prod(w.shape).item() for w in model.trainable_weights),
        "non_trainable_parameters": sum(
            np.prod(w.shape).item() for w in model.non_trainable_weights
        ),
        "total_parameters": model.count_params(),
        "layers": layers,
        "tracks": {"A": "paper-aligned dictionary reference", "D": "full-hashing extension"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CNN_CONFIG)
    parser.add_argument("--output", type=Path, required=True, help="Fresh ignored output directory")
    args = parser.parse_args()
    config = load_cnn_configuration(args.config)
    host = host_information()
    before = process_memory()
    model = build_model(config)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    model.summary(print_fn=summary.append, line_length=105)
    (args.output / "model_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8", newline="\n"
    )
    metadata = architecture_metadata(model, config)
    write_json(args.output / "model_metadata.json", metadata)

    benchmark = {}
    for batch in (1, config.batch_size):
        tensor = tf.zeros((batch, *config.input_shape), dtype=tf.float32)
        model(tensor, training=False).numpy()
        timings = []
        for _ in range(3):
            start = time.perf_counter()
            prediction = model(tensor, training=False)
            values = prediction.numpy()
            timings.append(time.perf_counter() - start)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite forward-pass values")
        benchmark[str(batch)] = {
            "after_one_warmup_seconds": timings,
            "median_seconds": statistics.median(timings),
            "input_device": tensor.device,
            "output_device": prediction.device,
            "input_buffer_bytes": batch * int(np.prod(config.input_shape)) * 4,
        }

    checkpoint = args.output / "initial_model.keras"
    model.save(checkpoint)
    element_bytes = sum(np.prod(w.shape).item() * tf.as_dtype(w.dtype).size for w in model.weights)
    output_bytes = sum(
        int(np.prod(layer["output_shape"][1:])) * config.batch_size * 4
        for layer in metadata["layers"]
    )
    resources = {
        "host": host,
        "before_build": before,
        "after_benchmarks_and_save": process_memory(),
        "forward_benchmark": benchmark,
        "model_file_bytes": checkpoint.stat().st_size,
        "initial_model_sha256": file_sha256(checkpoint),
        "parameter_buffer_bytes": element_bytes,
        "sum_of_float32_layer_outputs_and_input_bytes_at_configured_batch": output_bytes,
        "activation_estimate_scope": "Listed outputs only; excludes framework and backprop buffers",
        "benchmark_source": "Synthetic binary zero tensors; no corpus access",
    }
    write_json(args.output / "resource_report.json", resources)
    render_model_figures(metadata, args.output)
    print("Constructed", metadata["total_parameters"], "parameters with", config.fingerprint)


if __name__ == "__main__":
    main()
