"""Audit the corpus and generate aggregate EDA with the frozen split."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.split_dataset import ARCHIVE, corpus_inputs
from src.data.eda import class_summary, create_figures, development_summary, source_components
from src.data.equivalence import audit_equivalence
from src.data.splitter import canonical_json, verify_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True, help="Frozen split manifest")
    parser.add_argument("--output", type=Path, required=True, help="Fresh EDA directory")
    args = parser.parse_args()
    rows, source, phase01 = corpus_inputs()
    manifest = json.loads(args.split.read_bytes())
    source_representation = phase01["source_representation"]
    if manifest["corpus_sha256"] != source_representation["reconstructed_export_sha256"]:
        raise ValueError("Split manifest refers to a different corpus")
    split = verify_split(rows, manifest)
    counts = source_components(
        ARCHIVE, source["input"]["sha256"], source_representation["csv_member"]["name"], rows
    )
    component_totals = Counter()
    for group, count in counts.items():
        component_totals[group.partition(":")[0]] += count
    if dict(component_totals) != source_representation["derived_csv_rows"]:
        raise ValueError("CSV component counts differ from Phase 01")

    membership = manifest["membership"]
    development_ids = set(membership["train"]) | set(membership["validation"])
    development, lengths = development_summary(
        [row for row in rows if row.sample_id in development_ids]
    )
    statistics = {
        "corpus": class_summary(rows),
        "source_groups": len(counts),
        "component_rows_by_source_label": dict(component_totals),
        "source_component_histogram": dict(Counter(str(count) for count in counts.values())),
        "development": development,
        "split_manifest_sha256": split["manifest_sha256"],
    }
    equivalence = audit_equivalence(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "dataset_statistics.json").write_bytes(canonical_json(statistics))
    (args.output / "equivalence_report.json").write_bytes(canonical_json(equivalence))
    create_figures(args.output / "figures", statistics, lengths, equivalence, split)
    print("EDA verified against", split["manifest_sha256"])


if __name__ == "__main__":
    main()
