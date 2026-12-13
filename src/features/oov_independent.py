"""Run and verify the single post-selection audit of the frozen OOV encoder."""

import json
from pathlib import Path

from src.data.loader import file_sha256
from src.features.collision_analysis import evaluate
from src.features.dataset_pipeline import ROOT, approved_inputs, records_for, write_json
from src.features.equivalence import read_sparse
from src.features.oov_protocol import FEATURE_ROOT, load_frozen, observation, verify_inputs
from src.preprocessing.token_audit import PARTITIONS

IMPLEMENTATION = (
    "src/features/oov_encoder.py",
    "src/features/collision_analysis.py",
    "src/features/oov_protocol.py",
    "src/features/vocabulary.py",
    "src/features/matrix_encoder.py",
    "scripts/compare_oov_strategies.py",
)


def baseline_comparison() -> dict:
    collisions = json.loads((FEATURE_ROOT / "equivalence_report.json").read_bytes())[
        "matrix_identity"
    ]
    coverage = json.loads((FEATURE_ROOT / "coverage_report.json").read_bytes())
    return {
        "cross_partition_groups": collisions["cross_partition_groups"],
        "train_test_groups": collisions["pairwise_cross_partition_groups"]["train__test"],
        "mixed_label_groups": collisions["mixed_label_groups"],
        "mixed_retained_groups": collisions["mixed_label_groups_among_retained"],
        "mixed_label_requests": collisions["mixed_label_requests"],
        "affected_requests": {
            name: value["requests_in_cross_partition_groups"]
            for name, value in collisions["by_partition"].items()
        },
        "oov_rate": {name: value["oov_rate"] for name, value in coverage.items()},
        "coverage_rate": {name: value["coverage_rate"] for name, value in coverage.items()},
        "empty_matrices": sum(value["empty_encoded_matrices"] for value in coverage.values()),
    }


def independent_audit(preprocessed: Path, frozen: Path, experiment: Path, output: Path) -> None:
    marker = frozen / "independent_audit_started.json"
    if marker.exists():
        raise ValueError("This frozen selection already has an independent audit attempt")
    verify_inputs(preprocessed)
    encoder, decision = load_frozen(frozen, experiment)
    implementation = {name: file_sha256(ROOT / name) for name in IMPLEMENTATION}
    output.mkdir(parents=True, exist_ok=False)
    with marker.open("x", encoding="utf-8") as stream:
        json.dump({"selected_encoder_sha256": decision["selected_encoder_sha256"]}, stream)
    write_json(output / "implementation_seal.json", implementation)

    inputs, _ = approved_inputs(ROOT / "configs/features.yaml", preprocessed)
    records = {
        partition: [observation(record) for _, record in records_for(inputs, partition)]
        for partition in PARTITIONS
    }
    result, elapsed = evaluate(records, encoder, output)
    if {record.sample_id for rows in records.values() for record in rows} != set(inputs.verified):
        raise ValueError("Independent audit does not cover the frozen request IDs")

    # Re-encode for verification only. No collision metrics or selection are recomputed.
    reloaded, seal = load_frozen(frozen, experiment)
    if seal != decision or implementation != {
        name: file_sha256(ROOT / name) for name in IMPLEMENTATION
    }:
        raise ValueError("Frozen encoder implementation or decision changed")
    for partition, rows in records.items():
        artifact = result["partitions"][partition]
        path = output / artifact["file"]
        if file_sha256(path) != artifact["sha256"]:
            raise ValueError(f"Encoded artifact changed in {partition}")
        offsets, active = read_sparse(path, len(rows))
        for index, row in enumerate(rows):
            if tuple(active[offsets[index] : offsets[index + 1]]) != reloaded.indices(row.tokens):
                raise ValueError(f"Selected encoder mismatch in {partition} sample {row.sample_id}")
    write_json(
        output / "independent_audit.json",
        {
            "candidate": decision["candidate"],
            "selected_encoder_sha256": decision["selected_encoder_sha256"],
            "selected_vocabulary_sha256": decision["selected_vocabulary_sha256"],
            "split_sha256": decision["split_sha256"],
            "independent_audit_count": 1,
            "encoding_runtime_seconds": elapsed,
            "verification": "Reloaded encoder and verified each sparse row without reauditing",
            "original_A": baseline_comparison(),
            "selected": result,
        },
    )
    print(
        "Independently audited", result["unique_sample_ids"], "requests with", decision["candidate"]
    )
    print("Cross-partition encoded groups:", result["collisions"]["cross_partition_groups"])
