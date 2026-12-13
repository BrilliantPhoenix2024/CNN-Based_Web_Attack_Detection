"""Compute aggregate corpus and development-only feature statistics and figures."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from src.data.equivalence import PERCENT_ESCAPE, Request
from src.data.loader import file_sha256
from src.data.scully import HEADER, LABELS, fields
from src.data.splitter import SPLITS

CLASS_NAMES = ("Normal", "Anomalous")
COLORS = ("#16616E", "#B65432")


def source_components(
    path: Path,
    expected_hash: str,
    member_name: str,
    rows: list[Request],
) -> dict[str, int]:
    if file_sha256(path) != expected_hash:
        raise ValueError("Phase 01 source archive changed")
    counts: Counter[str] = Counter()
    with ZipFile(path) as archive, archive.open(member_name) as stream:
        if fields(next(stream)) != HEADER:
            raise ValueError("Unexpected source schema")
        for line in stream:
            record = fields(line)
            if record[-1] not in LABELS or not record[0].isdigit():
                raise ValueError("Invalid source label or packet index")
            counts[f"{record[-1].decode()}:{record[0].decode()}"] += 1
    if counts.keys() != {row.source_group for row in rows}:
        raise ValueError("Source components and reconstructed objects differ")
    return dict(counts)


def class_summary(rows: list[Request]) -> dict:
    counts = Counter(row.label for row in rows)
    return {
        "total": len(rows),
        "class_counts": dict(zip(CLASS_NAMES, (counts[0], counts[1]), strict=True)),
        "class_percent": {
            name: 100 * counts[label] / len(rows) if rows else 0
            for label, name in enumerate(CLASS_NAMES)
        },
    }


def describe(values: list[int]) -> dict:
    if not values:
        raise ValueError("Cannot describe an empty sample")
    array = np.asarray(values, dtype=np.int64)
    quantiles = np.percentile(array, [1, 25, 50, 75, 95, 99])
    return {
        "min": int(array.min()),
        "max": int(array.max()),
        "mean": float(array.mean()),
        "population_sd": float(array.std()),
        **dict(
            zip(("p01", "q1", "median", "q3", "p95", "p99"), map(float, quantiles), strict=True)
        ),
    }


def parameters(row: Request) -> tuple[list[bytes], list[bytes]]:
    query = row.url.partition(b"?")[2]
    return (
        [part for part in query.split(b"&") if part],
        [part for part in row.payload.split(b"&") if part],
    )


def development_summary(rows: list[Request]) -> tuple[dict, dict[str, list[int]]]:
    lengths: dict[str, list[int]] = {
        "request_length": [],
        "url_length": [],
        "payload_length": [],
        "query_parameter_count": [],
        "parameter_count": [],
    }
    methods: dict[str, Counter[str]] = {name: Counter() for name in CLASS_NAMES}
    names: Counter[bytes] = Counter()
    pair_tokens: Counter[bytes] = Counter()
    token_shapes: Counter[str] = Counter()
    structure: Counter[str] = Counter()
    for row in rows:
        method = row.method.decode("ascii")
        methods[CLASS_NAMES[row.label]][method] += 1
        query, body = parameters(row)
        values = (row.length, len(row.url), len(row.payload), len(query), len(query) + len(body))
        for key, value in zip(lengths, values, strict=True):
            lengths[key].append(value)
        structure["empty_payload"] += not row.payload
        structure["nonempty_payload"] += bool(row.payload)
        structure["query_present"] += b"?" in row.url
        structure["absolute_target"] += row.url.startswith((b"http://", b"https://"))
        structure["valid_percent_escape"] += bool(
            PERCENT_ESCAPE.search(row.url) or PERCENT_ESCAPE.search(row.payload)
        )
        structure["unparsed_percent"] += any(
            b"%" in PERCENT_ESCAPE.sub(b"", value) for value in (row.url, row.payload)
        )
        structure["plus_sign"] += b"+" in row.url or b"+" in row.payload
        structure["unexpected_method"] += method not in {"GET", "POST", "PUT"}
        for token in query + body:
            name, marker, _ = token.partition(b"=")
            names[name] += 1
            pair_tokens[token] += 1
            token_shapes["pair" if marker else "bare"] += 1
            token_shapes["encoded"] += bool(PERCENT_ESCAPE.search(token))
            structure["empty_parameter_name"] += not name
    # Rank frequencies without publishing literal names or values from captures.
    method_totals = Counter()
    for counts in methods.values():
        method_totals.update(counts)
    return {
        **class_summary(rows),
        "methods_by_class": {name: dict(counts) for name, counts in methods.items()},
        "methods": dict(method_totals),
        "lengths": {name: describe(values) for name, values in lengths.items()},
        "structure_counts": dict(structure),
        "parameter_name_distinct": len(names),
        "parameter_name_rank_frequencies": sorted(names.values(), reverse=True)[:30],
        "distinct_parameter_tokens": len(pair_tokens),
        "parameter_token_rank_frequencies": sorted(pair_tokens.values(), reverse=True)[:30],
        "parameter_token_shape_frequencies": dict(token_shapes),
    }, lengths


def create_figures(
    destination: Path,
    report: dict,
    lengths: dict,
    equivalence: dict,
    split: dict,
) -> None:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
        }
    )

    def save(fig, ax, name, title, caption):
        ax.set_title(title, loc="left", pad=10)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        fig.text(0.13, 0.02, caption, color="#344054", fontsize=8)
        fig.tight_layout(rect=(0.02, 0.07, 0.99, 0.99))
        fig.savefig(destination / f"{name}.png", dpi=300, metadata={"Software": "EDA pipeline"})
        fig.savefig(destination / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)

    def bars(name, title, values, caption, ylabel="Requests"):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(list(values), list(values.values()), color=COLORS[0])
        ax.set_ylabel(ylabel)
        save(fig, ax, name, title, caption)

    def class_bars(name, title, labels, series, caption):
        fig, ax = plt.subplots(figsize=(7, 4))
        for index, (class_name, color) in enumerate(zip(CLASS_NAMES, COLORS, strict=True)):
            ax.bar(
                np.arange(len(labels)) + 0.35 * index,
                series[index],
                0.35,
                label=class_name,
                color=color,
            )
        ax.set_xticks(np.arange(len(labels)) + 0.175, labels)
        ax.set_ylabel("Requests")
        ax.legend(frameon=False)
        save(fig, ax, name, title, caption)

    development = report["development"]
    bars(
        "01_classes",
        "Corpus class distribution",
        report["corpus"]["class_counts"],
        "Counts use reconstructed requests as the unit.",
    )
    bars("02_methods", "HTTP methods", development["methods"], "Training and validation only.")
    methods = sorted(development["methods"])
    class_bars(
        "03_methods_by_class",
        "HTTP methods by class",
        methods,
        [[development["methods_by_class"][c].get(m, 0) for m in methods] for c in CLASS_NAMES],
        "Training and validation only.",
    )

    for number, key, title, xlabel in (
        (4, "request_length", "Complete request length", "Request bytes"),
        (5, "url_length", "Request-target length", "URL bytes"),
        (6, "payload_length", "Body length", "Payload bytes"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        values = lengths[key]
        caption = "Training and validation only. 30 linear bins."
        if key == "request_length":
            ax.hist(values, bins=30, color=COLORS[0])
        else:
            minimum = min(values)
            edges = np.geomspace(max(1, minimum), max(values) + 1, 34)
            if minimum == 0:
                edges = np.r_[0, edges]
            ax.hist(values, bins=edges, color=COLORS[0])
            ax.set_xscale("symlog", linthresh=1)
            caption = "Training and validation only. Positive bins are log-spaced."
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Requests per bin")
        save(
            fig,
            ax,
            f"{number:02}_{key}",
            title,
            caption,
        )

    fig, ax = plt.subplots(figsize=(7, 4))
    parameter_counts = Counter(lengths["parameter_count"])
    ax.bar(
        sorted(parameter_counts),
        [parameter_counts[k] for k in sorted(parameter_counts)],
        color=COLORS[0],
    )
    ax.set_xlabel("Query and body components")
    ax.set_ylabel("Requests")
    save(
        fig,
        ax,
        "07_parameter_count",
        "Parameter count per request",
        "Training and validation only.",
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    component_hist = sorted((int(k), v) for k, v in report["source_component_histogram"].items())
    ax.bar([k for k, _ in component_hist], [v for _, v in component_hist], color=COLORS[0])
    ax.set_xticks([k for k, _ in component_hist])
    ax.set_xlabel("CSV components per source request")
    ax.set_ylabel("Requests")
    save(
        fig,
        ax,
        "08_components",
        "Source CSV component counts",
        "Full corpus structural audit. Every component maps to one source group.",
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    keys = ("exact", "header_free", "url_payload", "normalized", "protected")
    for index, (field, label) in enumerate(
        (("repeated_groups", "Repeated"), ("conflicting_groups", "Mixed label"))
    ):
        bars_for_metric = ax.bar(
            np.arange(len(keys)) + 0.35 * index,
            [equivalence[k][field] for k in keys],
            0.35,
            label=label,
            color=COLORS[index],
        )
        if field == "conflicting_groups":
            ax.bar_label(bars_for_metric, padding=2, fontsize=8)
    ax.set_xticks(
        np.arange(len(keys)) + 0.175,
        ("Exact", "Header-free", "URL/body", "Normalized", "Protected"),
    )
    ax.set_ylabel("Groups")
    ax.legend(frameon=False)
    save(
        fig,
        ax,
        "09_equivalence",
        "Duplicate and conflicting equivalence groups",
        "Full corpus audit. A repeated group contains two or more requests.",
    )

    names = (*SPLITS, "quarantine")
    labels = [name.capitalize() for name in names]
    bars(
        "10_split_sizes",
        "Frozen dataset split sizes",
        {label: split["split_sizes"][name] for name, label in zip(names, labels, strict=True)},
        "Quarantine is excluded from all evaluation splits.",
    )
    class_bars(
        "11_split_classes",
        "Class distribution across splits",
        labels,
        [[split["class_counts"][name][str(i)] for name in names] for i in range(2)],
        "Counts use one reconstructed request per sample.",
    )
