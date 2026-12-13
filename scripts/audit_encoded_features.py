"""Verify every encoded vector and summarize matrix collisions."""

import argparse
from pathlib import Path

from src.data.loader import file_sha256
from src.features.dataset_pipeline import PREPROCESSING, ROOT, approved_inputs, write_json
from src.features.equivalence import audit_features
from src.features.figures import render_figures
from src.features.oov_independent import independent_audit
from src.features.oov_protocol import EXPERIMENT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/features.yaml")
    parser.add_argument("--preprocessed", type=Path, default=PREPROCESSING / "local/run-a")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--encoded", type=Path, help="Local output from build_features")
    mode.add_argument("--selected", type=Path, help="Frozen Phase 04B development directory")
    parser.add_argument("--output", type=Path, help="Fresh output directory for the selected audit")
    parser.add_argument("--experiment", type=Path, default=EXPERIMENT)
    args = parser.parse_args()
    if args.selected:
        if args.output is None:
            parser.error("--selected requires --output")
        independent_audit(args.preprocessed, args.selected, args.experiment, args.output)
        return
    if args.output is not None:
        parser.error("--output requires --selected")
    inputs, config = approved_inputs(args.config, args.preprocessed)
    directory = args.encoded
    audit = audit_features(inputs, config, directory)
    write_json(directory / "equivalence_report.json", audit)
    render_figures(directory, inputs, audit)

    files = sorted(
        path for path in directory.rglob("*") if path.is_file() and path.name != "checksums.sha256"
    )
    lines = [f"{file_sha256(path)}  {path.relative_to(directory).as_posix()}\n" for path in files]
    (directory / "checksums.sha256").write_text("".join(lines), encoding="ascii", newline="\n")
    print("Audited", audit["verified_counts"], "encoded requests")
    print("Cross-partition matrix groups:", audit["matrix_identity"]["cross_partition_groups"])


if __name__ == "__main__":
    main()
