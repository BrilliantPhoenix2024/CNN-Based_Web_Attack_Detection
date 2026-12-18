"""Run approved local model inference on one inert HTTP text capture."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from src.models.demo_examples import EXAMPLES
from src.models.inference import MAX_BYTES, Inference, InputError
from src.models.inference_registry import DEFAULT, ArtifactError, Registry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List approved artifacts and their verification status")
    run = commands.add_parser("analyze", help="Analyze a synthetic capture")
    run.add_argument("--model", default=DEFAULT)
    run.add_argument("--json", action="store_true")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path)
    source.add_argument("--stdin", action="store_true")
    source.add_argument("--example", choices=EXAMPLES)
    args = parser.parse_args(argv)
    try:
        registry = Registry()
        if args.command == "list":
            for model, error in registry.inventory():
                print(f"{model.identifier:12} {model.name} | {error or 'SHA-256 verified'}")
            return 0
        if args.example:
            raw = EXAMPLES[args.example][1]
        elif args.stdin:
            raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        else:
            with args.file.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
        result = Inference(registry).analyze(args.model, raw)
    except InputError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2
    except (ArtifactError, OSError) as exc:
        print(f"Artifact or file error: {exc}", file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(asdict(result), allow_nan=False))
    else:
        print(
            f"{result.model} | {result.predicted_class} | score {result.anomaly_score:.8f} "
            f"| threshold > {result.threshold} | {result.milliseconds['inference']:.2f} ms"
        )
        print(f"SHA-256 {result.model_sha256}")
        print(json.dumps(result.features))
    return 0


if __name__ == "__main__":
    sys.exit(main())
