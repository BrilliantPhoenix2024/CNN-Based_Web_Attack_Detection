"""Compare the preregistered encoders exclusively on training and validation."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

from src.data.loader import file_sha256
from src.features.collision_analysis import choose_candidate, evaluate
from src.features.dataset_pipeline import PREPROCESSING, write_json
from src.features.oov_encoder import OOVEncoder
from src.features.oov_protocol import (
    EXPERIMENT,
    ORIGINAL,
    development_rows,
    freeze,
    load_config,
    verify_inputs,
)
from src.features.vocabulary import Vocabulary, fit_training


def comparison_table(path: Path, results: dict, times: dict) -> None:
    rows = []
    for name, result in results.items():
        stats = result["combined_token_statistics"]
        collisions = result["collisions"]
        parts = result["partitions"]
        rows.append(
            {
                "candidate": name,
                "known_tokens": result["known_tokens"],
                "reserved_or_hash_positions": stats["available_hash_or_oov_positions"],
                "occupied_positions": stats["occupied_hash_or_oov_positions"],
                "development_coverage": stats["coverage_rate"],
                "development_oov": stats["oov_rate"],
                "mergers": collisions["distinct_token_set_mergers"],
                "train_validation_overlap": collisions["pairwise_cross_partition_groups"][
                    "train__validation"
                ],
                "affected_overlap_requests": sum(
                    p.get("requests_in_cross_partition_groups", 0)
                    for p in collisions["by_partition"].values()
                ),
                "mixed_groups": collisions["mixed_label_groups"],
                "mixed_requests": collisions["mixed_label_requests"],
                "ambiguity_floor": collisions["ambiguity_floor"],
                "empty_matrices": sum(p["empty_matrices"] for p in parts.values()),
                "sparse_array_bytes": result["sparse_array_bytes"],
                "compressed_bytes": result["compressed_bytes"],
                "encoding_seconds": f"{times[name]:.6f}",
            }
        )
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=EXPERIMENT)
    parser.add_argument("--preprocessed", type=Path, default=PREPROCESSING / "local/run-a")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify-against", type=Path, help="Compare deterministic outputs without selection"
    )
    args = parser.parse_args()
    config, strategies = load_config(args.experiment)
    split = verify_inputs(args.preprocessed)
    records = development_rows(args.preprocessed, split["membership"])
    fitted, training_terms, documents = fit_training(
        (row.tokens for row in records["train"]),
        max_known_tokens=strategies["A"].known_capacity,
        min_term_frequency=config["min_term_frequency"],
    )
    if fitted != Vocabulary.load(ORIGINAL / "vocabulary.json"):
        raise ValueError("Training refit does not match frozen Candidate A")
    vocabularies, results, times = {}, {}, {}
    for name, strategy in strategies.items():
        vocabulary = (
            None
            if strategy.mode == "full_hash"
            else Vocabulary(fitted.entries[: strategy.known_capacity])
        )
        vocabularies[name] = vocabulary
        encoder = OOVEncoder(strategy, config["hash_seed"], vocabulary)
        result, elapsed = evaluate(records, encoder)
        results[name] = {"strategy": asdict(strategy), **result}
        times[name] = elapsed

    args.output.mkdir(parents=True, exist_ok=False)
    report = args.output / "development_results.json"
    write_json(
        report,
        {
            "scope": ["train", "validation"],
            "training_documents": documents,
            "unique_training_terms": len(training_terms),
            "candidate_results": results,
        },
    )
    write_json(args.output / "timing.json", times)
    comparison_table(args.output / "candidate_comparison.csv", results, times)
    if args.verify_against:
        if file_sha256(report) != file_sha256(args.verify_against / report.name):
            raise ValueError("Deterministic development comparison changed")
        print("Verified development outputs without reselecting a candidate.")
        return
    selected, scores = choose_candidate(results)
    freeze(
        args.output,
        selected,
        strategies[selected],
        config["hash_seed"],
        vocabularies[selected],
        args.experiment,
        scores,
    )
    print("Selected and sealed", selected, "using training and validation only.")


if __name__ == "__main__":
    main()
