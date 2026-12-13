"""Render aggregate feature diagnostics and two training-only binary matrices."""

import json
from pathlib import Path

import numpy as np

from src.data.eda import CLASS_NAMES, COLORS
from src.features.dataset_pipeline import FeatureInputs
from src.features.equivalence import read_sparse
from src.features.matrix_encoder import densify
from src.features.vocabulary import POSITIONS
from src.preprocessing.token_audit import PARTITIONS


def render_figures(directory: Path, inputs: FeatureInputs, audit: dict) -> None:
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
    figures = directory / "figures"
    figures.mkdir()
    stats = json.loads((directory / "vocabulary_statistics.json").read_bytes())
    coverage = json.loads((directory / "coverage_report.json").read_bytes())
    manifest = json.loads((directory / "encoding_manifest.json").read_bytes())
    compiled = manifest["partitions"]["train"]
    members = inputs.membership["train"]
    offsets, positions = read_sparse(directory / compiled["sparse_file"], len(members))
    active = np.diff(offsets)
    labels = np.asarray([inputs.verified[member].label for member in members])

    def save(fig, ax, name, title, caption, *, grid=True):
        ax.set_title(title, loc="left", pad=10)
        if grid:
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
        fig.text(0.13, 0.02, caption, color="#344054", fontsize=8)
        fig.tight_layout(rect=(0.02, 0.07, 0.99, 0.99))
        fig.savefig(figures / f"{name}.png", dpi=300, metadata={"Software": "Feature audit"})
        fig.savefig(figures / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)

    def bar(name, title, names, values, caption, ylabel, fmt="%.0f"):
        fig, ax = plt.subplots(figsize=(7, 4))
        marks = ax.bar(names, values, color=COLORS[0])
        ax.bar_label(marks, fmt=fmt, padding=3, fontsize=8)
        ax.set_ylim(0, max(1e-8, max(values)) * 1.17)
        ax.set_ylabel(ylabel)
        save(fig, ax, name, title, caption)

    fig, ax = plt.subplots(figsize=(7, 4))
    hist = sorted((int(k), v) for k, v in stats["included_term_frequency_histogram"].items())
    ax.loglog([k for k, _ in hist], [v for _, v in hist], ".", color=COLORS[0], markersize=4)
    ax.set_xlabel("Training occurrences per token")
    ax.set_ylabel("Distinct vocabulary terms")
    save(
        fig,
        ax,
        "01_vocabulary_frequency",
        "Training vocabulary term frequencies",
        "Training vocabulary only. Both axes are logarithmic.",
    )

    names = [name.capitalize() for name in PARTITIONS]
    caption = "Post-freeze diagnostic. Rates weight each token occurrence."
    bar(
        "02_coverage",
        "Vocabulary coverage",
        names,
        [100 * coverage[p]["coverage_rate"] for p in PARTITIONS],
        caption,
        "Covered tokens (%)",
        "%.2f",
    )
    bar(
        "03_oov",
        "Out-of-vocabulary token rates",
        names,
        [100 * coverage[p]["oov_rate"] for p in PARTITIONS],
        caption,
        "Unknown tokens (%)",
        "%.2f",
    )

    for name, title, values, units in (
        ("04_active_features", "Active binary features", active, "Active positions per request"),
        (
            "05_sparsity",
            "Binary matrix sparsity",
            100 * (1 - active / POSITIONS),
            "Zero positions (%)",
        ),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(values, bins=32, color=COLORS[0])
        ax.set_xlabel(units)
        ax.set_ylabel("Training requests per bin")
        save(fig, ax, name, title, "Training split only. Counts include the reserved OOV position.")

    for label, name in enumerate(CLASS_NAMES):
        candidates = np.flatnonzero(labels == label)
        median = np.median(active[candidates])
        selected = candidates[np.argmin(np.abs(active[candidates].astype(float) - median))]
        sparse = positions[offsets[selected] : offsets[selected + 1]]
        matrix = densify((sparse,))[0, :, :, 0]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(matrix, vmin=0, vmax=1, cmap="Greys", interpolation="nearest", aspect="equal")
        ax.set_xlabel("Matrix column")
        ax.set_ylabel("Matrix row")
        save(
            fig,
            ax,
            f"{6 + label:02}_{name.lower()}_matrix",
            f"{name} training request matrix",
            f"Actual output nearest to class median. {len(sparse)} active positions.",
            grid=False,
        )

    known = stats["known_tokens"]
    bar(
        "08_capacity",
        "Matrix capacity and vocabulary selection",
        ["Known", "OOV reserve", "Unused", "Excluded terms"],
        [known, 1, POSITIONS - known - 1, stats["excluded_unique_tokens"]],
        "Known, reserved and unused positions total 34,000. Excluded terms use the OOV reserve.",
        "Positions or excluded terms",
    )
    actual = audit["matrix_identity"]
    projected = audit["new_equality_after_vocabulary_projection"]
    bar(
        "09_collisions",
        "New encoded equality and overlap",
        ["New groups", "Cross-partition", "Mixed label", "Mixed retained"],
        [
            projected["groups"],
            actual["cross_partition_groups"],
            actual["mixed_label_groups"],
            actual["mixed_label_groups_among_retained"],
        ],
        "New groups merge distinct raw token sets. Other bars summarize exact matrix equality.",
        "Matrix groups",
    )
