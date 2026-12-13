"""Render Phase 04B comparison figures from frozen measured reports."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def render(directory: Path) -> None:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
        }
    )
    development = json.loads((directory / "development_results.json").read_bytes())[
        "candidate_results"
    ]
    independent = json.loads((directory / "independent_audit.json").read_bytes())
    with (directory / "candidate_comparison.csv").open(newline="", encoding="utf-8") as stream:
        measured = {row["candidate"]: row for row in csv.DictReader(stream)}
    figures = directory / "figures"
    figures.mkdir()
    names = list(measured)
    chosen = independent["candidate"]
    colors = ["#B65432" if name == chosen else "#16616E" for name in names]
    x = np.arange(len(names))

    def save(fig, filename, caption):
        for ax in fig.axes:
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        fig.text(0.1, 0.02, caption, color="#344054", fontsize=8)
        fig.tight_layout(rect=(0.02, 0.07, 0.99, 0.99))
        fig.savefig(figures / f"{filename}.png", dpi=300, metadata={"Software": "OOV remediation"})
        fig.savefig(figures / f"{filename}.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)

    def bar(filename, title, values, units, caption, *, fmt="%.0f"):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar_label(ax.bar(names, values, color=colors), fmt=fmt, padding=3, fontsize=8)
        ax.set_ylim(0, max(1, max(values)) * 1.18)
        ax.set_title(title, loc="left")
        ax.set_ylabel(units)
        save(fig, filename, caption)

    def pair(filename, title, labels, first, second, legend, units, caption):
        fig, ax = plt.subplots(figsize=(7, 4))
        ticks = np.arange(len(labels))
        for i, series in enumerate((first, second)):
            marks = ax.bar(
                ticks + 0.35 * i,
                series,
                width=0.35,
                color=("#16616E", "#B65432")[i],
                label=legend[i],
            )
            ax.bar_label(marks, padding=2, fontsize=8)
        ax.set_xticks(ticks + 0.175, labels)
        ax.set_ylim(0, max(1, *first, *second) * 1.22)
        ax.set_title(title, loc="left")
        ax.set_ylabel(units)
        ax.legend(frameon=False)
        save(fig, filename, caption)

    pair(
        "01_development_collisions",
        "Development feature collisions",
        names,
        [development[n]["collisions"]["distinct_token_set_mergers"] for n in names],
        [int(measured[n]["train_validation_overlap"]) for n in names],
        ("Distinct-set mergers", "Train–validation overlap"),
        "Groups",
        "Training and validation only. A single group may satisfy both conditions.",
    )
    pair(
        "02_ambiguity",
        "Mixed-label feature ambiguity",
        names,
        [int(measured[n]["mixed_groups"]) for n in names],
        [int(measured[n]["ambiguity_floor"]) for n in names],
        ("Mixed-label groups", "Minority-count error floor"),
        "Group or request count",
        "Training and validation only. The floor is descriptive, not classifier performance.",
    )
    bar(
        "03_capacity",
        "Known vocabulary capacity",
        [development[n]["strategy"]["known_capacity"] for n in names],
        "Known slots",
        "D uses full hashing. B leaves the legacy position zero inactive.",
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    rates = [development[n]["combined_token_statistics"]["coverage_rate"] for n in names]
    marks = ax.bar(x, [100 * value if value is not None else 0 for value in rates], color=colors)
    ax.bar_label(
        marks,
        labels=[f"{100 * v:.2f}" if v is not None else "N/A" for v in rates],
        padding=3,
        fontsize=8,
    )
    ax.set_xticks(x, names)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Covered token occurrences (%)")
    ax.set_title("Development vocabulary occurrence coverage", loc="left")
    save(fig, "04_coverage", "Full hashing has no known-token dictionary to measure.")

    fig, ax = plt.subplots(figsize=(7, 4))
    utilization = [development[n]["combined_token_statistics"]["bucket_utilization"] for n in names]
    marks = ax.bar(
        x, [100 * value if value is not None else 0 for value in utilization], color=colors
    )
    ax.bar_label(
        marks,
        labels=[f"{100 * v:.1f}" if v is not None else "N/A" for v in utilization],
        padding=3,
        fontsize=8,
    )
    ax.set_xticks(x, names)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Occupied positions (%)")
    ax.set_title("OOV or full-hash bucket utilization", loc="left")
    save(fig, "05_utilization", "A and C use OOV positions; D uses all 34,000 hashable positions.")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, title, values, fmt in (
        (
            axes[0],
            "Sparse arrays (MiB)",
            [int(measured[n]["sparse_array_bytes"]) / 2**20 for n in names],
            "%.2f",
        ),
        (
            axes[1],
            "Encoding wall time (s)",
            [float(measured[n]["encoding_seconds"]) for n in names],
            "%.2f",
        ),
    ):
        ax.bar_label(ax.bar(names, values, color=colors), fmt=fmt, padding=2, fontsize=8)
        ax.set_ylim(0, max(values) * 1.25)
        ax.set_title(title, loc="left")
    save(
        fig,
        "06_memory_runtime",
        "Training and validation only. Times measure index construction in one execution.",
    )

    original = independent["original_A"]
    selected = independent["selected"]["collisions"]
    pair(
        "07_independent",
        "Original versus selected frozen encoder",
        ["Cross-partition", "Train–test", "Mixed label", "Mixed retained"],
        [
            original[k]
            for k in (
                "cross_partition_groups",
                "train_test_groups",
                "mixed_label_groups",
                "mixed_retained_groups",
            )
        ],
        [
            selected["cross_partition_groups"],
            selected["pairwise_cross_partition_groups"]["train__test"],
            selected["mixed_label_groups"],
            selected["mixed_label_groups_among_retained"],
        ],
        ("Original A", f"Selected {chosen}"),
        "Groups",
        "Full audit. Mixed-label groups include quarantine unless marked retained.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    render(parser.parse_args().directory)


if __name__ == "__main__":
    main()
