"""Fit the training vocabulary and encode the frozen partitions."""

import argparse
from pathlib import Path

from src.features.dataset_pipeline import PREPROCESSING, ROOT, approved_inputs, build_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/features.yaml")
    parser.add_argument("--preprocessed", type=Path, default=PREPROCESSING / "local/run-a")
    parser.add_argument("--output", type=Path, required=True, help="Fresh ignored output directory")
    args = parser.parse_args()
    inputs, config = approved_inputs(args.config, args.preprocessed)
    build_features(inputs, config, args.output)
    print("Encoded", sum(map(len, inputs.membership.values())), "requests")


if __name__ == "__main__":
    main()
