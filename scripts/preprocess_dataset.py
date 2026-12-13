"""Run Phase 03 on the pinned corpus and frozen Phase 02 split."""

import argparse
import json
from pathlib import Path

import yaml

from scripts.split_dataset import CORPUS, PHASE01, ROOT, corpus_inputs
from src.data.loader import file_sha256
from src.data.splitter import verify_split
from src.preprocessing.normalizer import BYTE_TEXT_ENCODING
from src.preprocessing.pipeline import run_preprocessing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/preprocessing.yaml")
    parser.add_argument("--output", type=Path, required=True, help="Fresh ignored output directory")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if (
        config["version"] != 1
        or config["byte_text_encoding"] != BYTE_TEXT_ENCODING
        or config["percent_encoding"] != "preserve_literal"
        or config["primary"] != {"include_method": False}
        or config["sensitivity"] != {"include_method": True}
        or type(config["max_request_bytes"]) is not int
        or config["max_request_bytes"] < 1
    ):
        raise ValueError("Invalid preprocessing v1 configuration")
    pinned = PHASE01 / "split_manifest.json"
    if file_sha256(pinned) != config["approved_split_sha256"]:
        raise ValueError("Frozen split SHA-256 mismatch")
    split = json.loads(pinned.read_bytes())
    rows, _, phase01 = corpus_inputs()
    expected_corpus = phase01["source_representation"]["reconstructed_export_sha256"]
    if (
        split["corpus_sha256"] != expected_corpus
        or config["approved_corpus_sha256"] != expected_corpus
    ):
        raise ValueError("Frozen corpus SHA-256 mismatch")
    verified = verify_split(rows, split)
    expected_report = json.loads((PHASE01 / "split_integrity_report.json").read_bytes())
    if verified != expected_report:
        raise ValueError("Approved split integrity report mismatch")
    run_preprocessing(CORPUS, rows, split, config, args.output)
    print("Preprocessed", len(rows), "requests under frozen split", verified["manifest_sha256"])


if __name__ == "__main__":
    main()
