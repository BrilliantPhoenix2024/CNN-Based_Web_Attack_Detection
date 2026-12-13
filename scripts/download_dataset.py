"""Import and audit an authorized local request export without network access."""

import argparse
import json
from pathlib import Path

from src.data.loader import file_sha256
from src.data.scully import export_archive
from src.data.validator import validate

REFERENCE_COUNTS = {"normal": 104_000, "malicious": 119_585, "total": 223_585}


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--format", choices=("jsonl", "scully-raw-v02"), default="jsonl")
    parser.add_argument("--expected-sha256", required=True, help="SHA-256 of the local input")
    parser.add_argument("--provenance", type=Path, required=True, help="Local provenance JSON")
    parser.add_argument("--output", type=Path, required=True, help="New directory for audit JSON")
    args = parser.parse_args()
    evidence = json.loads(args.provenance.read_text(encoding="utf-8"))
    required = ("dataset", "source", "release_evidence", "use_terms", "export_method")
    if not isinstance(evidence, dict) or any(
        not isinstance(evidence.get(key), str) or not evidence[key].strip() for key in required
    ):
        parser.error("provenance requires nonempty fields: " + ", ".join(required))
    dataset = "CSIC2010v2" if args.format == "jsonl" else "Scully CSIC 2010 RAW v02"
    if evidence["dataset"] != dataset:
        parser.error(f"the provenance dataset must be {dataset}")
    digest = file_sha256(args.input)
    if digest != args.expected_sha256.lower():
        parser.error("local export SHA-256 mismatch")
    scully = args.format == "scully-raw-v02"
    if not scully:
        stats = validate(args.input)
    args.output.mkdir(parents=True, exist_ok=False)

    representation = None
    if scully:
        reconstructed = args.output / "requests.jsonl"
        representation = export_archive(args.input, reconstructed)
        stats = validate(reconstructed)
        representation["reconstructed_export_sha256"] = file_sha256(reconstructed)
    if file_sha256(args.input) != digest:
        parser.error("local input changed during audit")

    write_json(
        args.output / "dataset_manifest.json",
        {
            "status": "local_export_audited",
            "identity_verification": "operator_supplied_evidence",
            "format": args.format if scully else "request-jsonl-base64-v1",
            "representation": "reconstructed_http_1x" if scully else "operator_supplied",
            "input": {
                "name": args.input.name,
                "sha256": digest,
                "bytes": args.input.stat().st_size,
            },
            "provenance": {key: evidence[key] for key in required},
            "paper_reference_counts": REFERENCE_COUNTS,
        },
    )
    write_json(
        args.output / "validation_report.json",
        {"status": "audited", "observations": stats, "source_representation": representation},
    )


if __name__ == "__main__":
    main()
