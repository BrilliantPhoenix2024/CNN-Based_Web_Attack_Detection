"""Check the frozen sparse baseline, diagnostic and sensitivity boundaries."""

import numpy as np
import pytest

from scripts import phase08_baselines as baselines
from scripts.phase08_diagnostics import group_interval, jsd, subgroup
from scripts.phase08_sensitivity import (
    allowed_metadata,
    alter,
    choose_quarantine_groups,
    collision_counts,
    exclusion_mask,
    guard_train_validation,
    row_keys,
)
from scripts.report_phase07 import decisions, score_metrics
from scripts.report_phase08 import AGGREGATES, verify
from src.data.loader import file_sha256


def test_protocol_freeze_rejects_reconfiguration(tmp_path, monkeypatch):
    proto = tmp_path / "experimental_protocol.json"
    monkeypatch.setattr(baselines, "PUBLIC", tmp_path)
    monkeypatch.setattr(baselines, "PROTOCOL", proto)
    monkeypatch.setattr(baselines, "require_frozen_split", lambda split: None)
    monkeypatch.setattr(baselines, "audit_representations", lambda path: None)
    monkeypatch.setattr(baselines, "file_sha256", lambda path: "fixture")
    monkeypatch.setattr(
        baselines.approved,
        "read",
        lambda path: {
            "corpus_sha256": "fixture",
            "input_lineage": {"fixture": True},
        }
        if path != proto
        else __import__("json").loads(proto.read_bytes()),
    )
    assert baselines.freeze()["rule"] == "score > 0.5"
    old = proto.read_bytes()
    baselines.freeze()
    assert old == proto.read_bytes() and b"\r" not in old
    monkeypatch.setattr(baselines, "SEED", -1)
    with pytest.raises(ValueError, match="Frozen protocol differs"):
        baselines.freeze()


def test_selection_cannot_consult_test_and_ties_keep_first():
    first = {"partition": "validation", "metrics": {"balanced_accuracy": 0.5}}
    assert baselines.choose([first, first.copy()]) == 0
    with pytest.raises(ValueError, match="validation"):
        baselines.choose([first, {**first, "partition": "test"}])
    with pytest.raises(ValueError, match="development-only"):
        baselines.dev_rows("A", "test")


def test_sparse_binary_encoding_and_positive_probability():
    x = baselines.csr(np.array([0, 1, 2, 3, 4]), np.array([0, 1, 0, 1]))
    assert x.shape == (4, 34000) and x.format == "csr" and x.nnz == 4
    y = [0, 1, 0, 1]
    model, _ = baselines.fit("logistic", {"C": 1.0}, x, y)
    assert decisions(baselines.scores(model, x)).tolist() == [False, True, False, True]
    assert score_metrics(y, np.zeros(4))[0]["recall"] == 0


def test_sensitivity_and_quarantine_isolation():
    with pytest.raises(ValueError, match="primary test"):
        allowed_metadata({}, "test")
    first, second = choose_quarantine_groups(["a", "b", "c", "d"])
    assert len(first) == len(second) == 2 and not first & second
    with pytest.raises(ValueError, match="straddle"):
        guard_train_validation(
            {
                "train": {"groups": ["a"]},
                "validation": {"groups": ["b"]},
                "quarantine": {"groups": ["a"]},
            }
        )
    assert exclusion_mask(["a", "a", "b"], [b"v", b"k", b"r"], {b"k"}).tolist() == [
        False,
        False,
        True,
    ]


def test_collision_and_error_statistics():
    x = baselines.csr(np.array([0, 1, 2, 3]), np.array([0, 0, 1]))
    y = np.array([0, 1, 1])
    record = collision_counts(x, y, {next(row_keys(x))})
    assert record["mixed_groups"] == record["minimum_deterministic_errors"] == 1
    assert record["requests_matching_reference"] == 2
    assert alter(x, "oov_drop", []).nnz == 1
    assert subgroup(y, np.array([0.6, 0.5, 0.9]), np.ones(3, bool))["false_negatives"] == 1
    assert jsd(np.array([1, 0]), np.array([0, 1])) == 1
    p = np.array([0.4, 0.6, 0.8])
    assert group_interval(["a", "a", "b"], y, p, p)["percentile_95_pp"] == [0, 0]


def test_aggregate_manifest_rejects_byte_changes(tmp_path):
    for name in AGGREGATES:
        (tmp_path / name).write_bytes(b"fixture\n")
    baselines.approved.write(
        tmp_path / "evaluation_manifest.json",
        {"aggregate_sha256": {n: file_sha256(tmp_path / n) for n in AGGREGATES}},
    )
    verify(tmp_path)
    path = tmp_path / AGGREGATES[0]
    path.write_bytes(b"fixture\r\n")
    with pytest.raises(ValueError, match="checksum"):
        verify(tmp_path)
