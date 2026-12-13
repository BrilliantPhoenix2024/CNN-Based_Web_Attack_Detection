import json
from pathlib import Path

import numpy as np
import pytest

from src.data.loader import file_sha256
from src.features.collision_analysis import Observation, choose_candidate, evaluate
from src.features.dataset_pipeline import write_json
from src.features.oov_encoder import OOVEncoder, Strategy, stable_bucket
from src.features.oov_protocol import development_rows, freeze, load_config, load_frozen
from src.features.vocabulary import SHAPE, fit_training

CONFIG = Path(__file__).resolve().parents[1] / "configs/oov_experiments.yaml"


def fitted_words():
    return fit_training([["known", "other"]], max_known_tokens=2, min_term_frequency=1)[0]


def test_stable_hash_and_reserved_capacity():
    import hashlib

    digest = hashlib.blake2b(b"unknown", key=(42).to_bytes(8, "little"), digest_size=8).digest()
    expected = int.from_bytes(digest, "little") % 64
    assert stable_bucket("unknown", 64, 42) == expected
    encoder = OOVEncoder(Strategy("bucket", 64, 33936, 2), 42, fitted_words())
    assert encoder.position("unknown") == expected
    assert list(encoder.known.values()) == [64, 65]
    assert encoder.indices(["known", "unknown", "unknown"]) == tuple(sorted((64, expected)))
    matrix = encoder.matrix(["known", "unknown"])
    assert matrix.shape == SHAPE and matrix.dtype == np.uint8 and matrix.sum() == 2
    assert set(np.unique(matrix)) == {0, 1}
    with pytest.raises(ValueError, match="capacity"):
        Strategy("bucket", 64, 33999, 2)


def test_reference_and_drop_preserve_known_mapping():
    vocab = fitted_words()
    base = OOVEncoder(Strategy("bucket", 1, 33999, 0), 42, vocab)
    drop = OOVEncoder(Strategy("drop", 0, 33999, 1), 42, vocab)
    assert base.known == drop.known == vocab.index()
    assert base.indices(["unknown"]) == (0,)
    assert drop.indices(["unknown"]) == () and drop.matrix(["unknown"]).sum() == 0


def example(i, label, tokens, original):
    return Observation(i, f"group-{i}", label, tuple(tokens), original)


def test_collision_and_classification_floor_and_reproducibility(tmp_path):
    encoder = OOVEncoder(Strategy("bucket", 1, 33999, 0), 42, fitted_words())
    records = {
        "train": [
            example(1, 0, ["known", "x"], "s1"),
            example(2, 0, ["known", "y"], "s2"),
        ],
        "validation": [
            example(3, 1, ["known", "z"], "s3"),
            example(4, 1, ["other"], "s4"),
        ],
    }
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    out_a.mkdir()
    out_b.mkdir()
    first, _ = evaluate(records, encoder, out_a)
    second, _ = evaluate(records, encoder, out_b)
    assert first == second
    assert file_sha256(out_a / "train_sparse.npz") == file_sha256(out_b / "train_sparse.npz")
    groups = first["collisions"]
    assert groups["groups"] == 2
    assert groups["distinct_token_set_mergers"] == 1
    assert groups["pairwise_cross_partition_groups"]["train__validation"] == 1
    assert groups["mixed_label_requests"] == 3 and groups["ambiguity_floor"] == 1
    assert first["partitions"]["train"]["occupied_hash_or_oov_positions"] == 1

    changed_labels = {
        key: [example(row.sample_id, 1 - row.label, row.tokens, row.original_set) for row in rows]
        for key, rows in records.items()
    }
    for key in records:
        assert [encoder.indices(row.tokens) for row in records[key]] == [
            encoder.indices(row.tokens) for row in changed_labels[key]
        ]


def test_development_loader_does_not_open_other_partitions(tmp_path):
    membership = {"train": [1], "validation": [2], "test": [3], "quarantine": [4]}
    for partition, sample in (("train", 1), ("validation", 2)):
        record = {
            "status": "processed",
            "tokens": ["safe"],
            "fingerprints": {"binary_set": "digest"},
            "metadata": {
                "source_group": str(sample),
                "sample_id": sample,
                "label": 0,
                "partition": partition,
            },
        }
        (tmp_path / f"{partition}.jsonl").write_text(json.dumps(record) + "\n")
    assert set(development_rows(tmp_path, membership)) == {"train", "validation"}


def test_selection_prefers_development_ambiguity_and_ignores_runtime_and_test():
    def result(floor, cross):
        return {
            "collisions": {
                "ambiguity_floor": floor,
                "distinct_token_set_mergers": 1,
                "pairwise_cross_partition_groups": {"train__validation": cross},
            },
            "combined_token_statistics": {"coverage_rate": 0.8},
            "sparse_array_bytes": 100,
            "strategy": {"paper_similarity_rank": 0},
        }

    a, d = result(5, 0), result(1, 2)
    a.update(independent_test={"collisions": 0}, runtime=0)
    d.update(independent_test={"collisions": 1000}, runtime=100)
    assert choose_candidate({"A": a, "D": d})[0] == "D"


@pytest.mark.parametrize("name", ["C64", "D"])
def test_serialized_encoder_reopens_and_detects_tampering(tmp_path, name):
    config, strategies = load_config(CONFIG)
    strategy = strategies[name]
    vocabulary = fitted_words() if name == "C64" else None
    write_json(tmp_path / "development_results.json", {"scope": ["train", "validation"]})
    freeze(tmp_path, name, strategy, config["hash_seed"], vocabulary, CONFIG, {})
    encoder, seal = load_frozen(tmp_path, CONFIG)
    original = OOVEncoder(strategy, config["hash_seed"], vocabulary)
    assert encoder.indices(["known", "unseen"]) == original.indices(["known", "unseen"])
    assert seal["fit_partitions"] == (["train"] if vocabulary else [])
    (tmp_path / "selected_encoder.json").write_text("{}")
    with pytest.raises(ValueError, match="seal"):
        load_frozen(tmp_path, CONFIG)
