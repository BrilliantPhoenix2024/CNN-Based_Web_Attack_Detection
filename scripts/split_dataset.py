"""Freeze a deterministic request-level split and write its integrity report."""

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from src.data.equivalence import Request, load_corpus
from src.data.splitter import canonical_json, make_split, verify_split

ROOT = Path(__file__).resolve().parents[1]
PHASE01 = ROOT / "artifacts/data"
ARCHIVE = ROOT / "data/raw/scully-raw-v02/scully-full-raw-v02.zip"
CORPUS = PHASE01 / "local/scully-raw-v02/requests.jsonl"


def corpus_inputs() -> tuple[list[Request], dict, dict]:
    manifest = json.loads((PHASE01 / "dataset_manifest.json").read_bytes())
    audit = json.loads((PHASE01 / "validation_report.json").read_bytes())
    if manifest["format"] != "scully-raw-v02" or audit["status"] != "audited":
        raise ValueError("Phase 01 audit is missing or incompatible")
    rows = load_corpus(CORPUS, audit["source_representation"]["reconstructed_export_sha256"])
    counts = Counter(row.label for row in rows)
    declared = audit["observations"]
    if len(rows) != declared["rows"] or dict(declared["class_counts"]) != {
        "normal": counts[0],
        "malicious": counts[1],
    }:
        raise ValueError("Phase 01 class distribution does not match the corpus")
    return rows, manifest, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data_split.yaml")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    rows, _, audit = corpus_inputs()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = make_split(
        rows, config, audit["source_representation"]["reconstructed_export_sha256"]
    )
    report = verify_split(rows, manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "split_manifest.json").write_bytes(canonical_json(manifest))
    (args.output / "split_integrity_report.json").write_bytes(canonical_json(report))
    print(report["split_sizes"], report["manifest_sha256"])


if __name__ == "__main__":
    main()
