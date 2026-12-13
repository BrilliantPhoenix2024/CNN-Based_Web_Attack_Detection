"""Render publication figures from the recorded benchmark and cost artifacts."""

import argparse
import csv
import json
import re
from pathlib import Path


def render(directory: Path) -> None:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.titleweight": "bold"})
    with (directory / "batch_benchmark.csv").open(newline="", encoding="utf-8") as stream:
        completed = [row for row in csv.DictReader(stream) if row["status"] == "completed"]
    resources = json.loads((directory / "resource_report.json").read_bytes())
    hardware = json.loads((directory / "hardware_report.json").read_bytes())
    estimates = json.loads((directory / "training_cost_estimates.json").read_bytes())
    output = directory / "figures"
    output.mkdir()
    colors = {"A": "#165f73", "D": "#b56237"}

    def save(fig, name, note):
        for ax in fig.axes:
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        fig.text(0.10, 0.02, note, color="#344054", fontsize=8)
        fig.tight_layout(rect=(0.02, 0.07, 0.99, 0.99))
        fig.savefig(output / f"{name}.png", dpi=300, metadata={"Software": "Training benchmark"})
        fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)

    for name, title, field, units, scale in (
        ("01_throughput", "Measured training throughput", "samples_per_s", "Requests / s", 1),
        ("02_memory", "Process peak RSS through training", "train_peak_rss_bytes", "MiB", 2**20),
        ("03_track_time", "Measured full-update time by track", "median_update_s", "Seconds", 1),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        for track in ("A", "D"):
            rows = sorted(
                (r for r in completed if r["track"] == track), key=lambda r: int(r["batch_size"])
            )
            ax.plot(
                [int(r["batch_size"]) for r in rows],
                [float(r[field]) / scale for r in rows],
                marker="o",
                color=colors[track],
                label=f"Track {track}",
            )
        ax.set_xticks(sorted({int(row["batch_size"]) for row in completed}))
        ax.set(xlabel="Batch size", ylabel=units, title=title)
        ax.legend(frameon=False)
        save(fig, name, "Development batches only. Unmeasured configurations are omitted.")

    cases = [case for case in resources["cases"] if case["status"] == "completed"]
    labels = [f"{c['track']} {c['batch_size']}" for c in cases]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5))
    pipeline, compute = [], []
    reference, vectorized = [], []
    for case in cases:
        phases = case["profiles"]["train_full"]["timing"]
        data = (phases["dense_seconds"]["mean"] + phases["tensor_seconds"]["mean"]) * 1000
        pipeline.append(data)
        compute.append(phases["total_seconds"]["mean"] * 1000 - data)
        probe = case["sparse_to_dense_probe"]
        reference.append(probe["reference_seconds"]["median"] * 1000)
        vectorized.append(probe["vectorized_seconds"]["median"] * 1000)
    left.bar(labels, compute, label="Model / optimizer", color="#165f73")
    left.bar(labels, pipeline, bottom=compute, label="Input", color="#e0a269")
    left.set(ylabel="Mean total ms", title="Complete update composition")
    for index, (input_ms, model_ms) in enumerate(zip(pipeline, compute, strict=True)):
        left.text(
            index,
            input_ms + model_ms + 8,
            f"{input_ms / (input_ms + model_ms):.1%}",
            ha="center",
            fontsize=8,
        )
    left.set_ylim(0, max(sum(values) for values in zip(pipeline, compute, strict=True)) * 1.22)
    left.legend(frameon=False, fontsize=8)
    ticks = range(len(labels))
    right.bar(
        [i - 0.17 for i in ticks], reference, 0.34, label="Approved row gather", color="#165f73"
    )
    right.bar(
        [i + 0.17 for i in ticks], vectorized, 0.34, label="Vectorized probe", color="#b56237"
    )
    right.set_xticks(list(ticks), labels)
    right.set(ylabel="Median ms", title="Sparse-to-dense only")
    right.legend(frameon=False, fontsize=8)
    save(
        fig,
        "04_pipeline",
        "Percent labels show input share. "
        + "The vectorized probe did not replace the training loader.",
    )

    combined = estimates["combined_two_trajectories_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = sorted(map(int, combined))
    for budget, color in ((200, "#165f73"), (400, "#b56237")):
        hours = f"epoch_{budget}_hours"
        median = [combined[str(i)]["median"][hours] for i in x]
        lower = [m - combined[str(i)]["p10"][hours] for i, m in zip(x, median, strict=True)]
        upper = [combined[str(i)]["p90"][hours] - m for i, m in zip(x, median, strict=True)]
        ax.errorbar(
            x,
            median,
            yerr=[lower, upper],
            marker="o",
            capsize=3,
            color=color,
            label=f"{budget} epochs per track",
        )
    ax.set_xticks(sorted({int(row["batch_size"]) for row in completed}))
    ax.set(
        xlabel="Batch size",
        ylabel="Combined projected hours",
        title="Estimated A + D training time",
    )
    ax.legend(frameon=False)
    save(
        fig,
        "05_duration",
        "P10–P90 timing scenarios, not measured durations or confidence intervals.",
    )

    fig, ax = plt.subplots(figsize=(7.5, 4))
    memory = {
        "Installed RAM": hardware["physical_ram_bytes"] / 2**30,
        "Free RAM at probe": hardware["available_ram_bytes"] / 2**30,
        "Max measured RSS": max(c["memory_after_training"]["peak_rss_bytes"] for c in cases)
        / 2**30,
    }
    for adapter in hardware["nvidia_adapter_inventory"]:
        match = re.search(r"(\d+) MiB", adapter)
        if match:
            memory["GPU VRAM inventory"] = int(match[1]) / 1024
            break
    ax.bar(
        list(memory),
        list(memory.values()),
        color=["#165f73", "#48798a", "#b56237", "#9d9c9d"][: len(memory)],
    )
    ax.set(ylabel="GiB", title="Host inventory and observed process memory")
    save(
        fig, "06_hardware", "GPU memory is inventory only. The local TensorFlow benchmark used CPU."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    render(parser.parse_args().directory)


if __name__ == "__main__":
    main()
