"""Check the frozen held-out evaluation contract without loading private artifacts."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.evaluate_phase07 import (
    HeldOutRows,
    checked_predictions,
    predict_read_only,
    resolve,
    write,
)
from scripts.report_phase07 import (
    AGGREGATES,
    decisions,
    paired,
    score_metrics,
    verify_aggregates,
    verify_prediction,
)
from src.data.loader import file_sha256
from src.training.audit_artifacts import (
    PHASE06C_SEALS,
    SELECTION_NAME,
    audit_representations,
    verify_audit_reproduction,
    verify_selection_reference,
    write_audit_json,
)
from src.training.batch_loader import BatchLoader

ROOT = Path(__file__).resolve().parents[1]


def fixture_manifest(root):
    path = ROOT / "artifacts/models/phase06c/final_checkpoint_selection.json"
    manifest = json.loads(path.read_bytes())
    for roles in manifest["tracks"].values():
        for role in roles.values():
            model = root / role["path"]
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_text(role["path"], encoding="ascii")
            role["sha256"] = file_sha256(model)
    return manifest


def test_checkpoint_aliases_and_hashes(tmp_path):
    manifest = fixture_manifest(tmp_path)
    models, roles = resolve(manifest, tmp_path)
    assert len(models) == 6 and len(roles) == 8
    for track in ("A", "D"):
        assert roles[f"{track}_200_best_validation"] == roles[f"{track}_400_best_validation"]
    path = tmp_path / next(iter(models.values()))["path"]
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash mismatch"):
        resolve(manifest, tmp_path)


def test_quarantine_and_development_are_excluded():
    data = (np.array([0, 0]), np.array([], dtype=np.uint16), np.array([4]), np.array([0]))
    for partition in ("train", "validation", "quarantine"):
        with pytest.raises(ValueError, match="independent partition"):
            HeldOutRows(*data, partition=partition)


def test_prediction_batches_include_tail_and_reject_reorder():
    ids, labels = np.array([9, 4, 6]), np.array([0, 1, 0])
    rows = HeldOutRows(np.array([0, 0, 0, 0]), np.array([], dtype=np.uint16), ids, labels)
    batches = BatchLoader(rows, 2, seed=42)
    runner = lambda x: np.full((len(x), 1), 0.5)  # noqa: E731
    assert checked_predictions(batches, runner, ids, labels).tolist() == [0.5] * 3
    with pytest.raises(ValueError, match="misaligned"):
        checked_predictions(batches, runner, ids[::-1], labels)
    with pytest.raises(ValueError, match="Invalid probability"):
        checked_predictions(batches, lambda x: np.ones((len(x) + 1, 1)), ids, labels)
    with pytest.raises(ValueError, match="Invalid probability"):
        checked_predictions(batches, lambda x: np.full((len(x), 1), np.nan), ids, labels)
    data = {
        "ids": ids,
        "labels": labels,
        "scores": np.full(3, 0.5),
        "density": np.zeros(3),
        "overlap": np.zeros(3),
    }
    with pytest.raises(ValueError, match="Labels differ"):
        verify_prediction(data, ids, 1 - labels)


def test_anomaly_mapping_threshold_and_exact_metrics():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.9, 0.5, 0.8])
    assert decisions(scores).tolist() == [False, True, False, True]
    metrics, curves = score_metrics(labels, scores)
    assert [metrics[k] for k in ("tn", "fp", "fn", "tp")] == [1, 1, 1, 1]
    assert metrics["accuracy"] == metrics["f1"] == metrics["roc_auc"] == 0.5
    assert metrics["average_precision"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert curves["recall"][0] == 0 and curves["recall"][-1] == 1
    assert paired(labels, scores, scores)["disagreement"] == 0
    assert score_metrics(labels, np.zeros(4))[0]["precision"] is None


def test_equal_scores_are_one_rank_group_and_order_independent():
    for labels in ([0, 1], [1, 0]):
        m, _ = score_metrics(labels, [0.5, 0.5])
        assert (m["roc_auc"], m["average_precision"], m["pr_auc"]) == (0.5, 0.5, 0.75)


def test_inference_state_guard():
    ids, labels = np.array([3]), np.array([1])
    rows = HeldOutRows(np.array([0, 0]), np.array([], dtype=np.uint16), ids, labels)
    batches = BatchLoader(rows, 1, seed=42)
    weights = np.array([1.0], dtype=np.float32)

    class Model:
        def get_weights(self):
            return [weights]

    def mutates(x):
        weights[0] += 1
        return np.full((len(x), 1), 0.6)

    scores, digest = predict_read_only(
        Model(), batches, lambda x: np.full((len(x), 1), 0.6), ids, labels
    )
    assert scores.tolist() == [0.6] and len(digest) == 64
    with pytest.raises(ValueError, match="Model state changed"):
        predict_read_only(Model(), batches, mutates, ids, labels)


def test_phase07_json_uses_canonical_utf8_and_preserves_precision(tmp_path):
    payload = {"label": "anomalous – café", "score": 0.12345678901234566}
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    write(first, payload)
    write(second, payload)
    expected = b'{\n  "label": "anomalous \\u2013 caf\\u00e9",\n  "score": 0.12345678901234566\n}\n'
    assert first.read_bytes() == second.read_bytes() == expected
    assert json.loads(expected.decode("utf-8")) == payload


def test_phase07_manifest_checks_exact_bytes_and_complete_inventory(tmp_path):
    path = tmp_path / "evaluation_metrics.json"
    write(path, {"accuracy": 0.12345678901234566})
    for name in set(AGGREGATES) - {path.name}:
        (tmp_path / name).write_bytes(b"fixture")
    hashes = {name: file_sha256(tmp_path / name) for name in AGGREGATES}
    manifest = tmp_path / "evaluation_manifest.json"
    write(manifest, {"aggregate_sha256": hashes})
    verify_aggregates(tmp_path)
    canonical = path.read_bytes()
    path.write_bytes(canonical.replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="Aggregate SHA-256 differs"):
        verify_aggregates(tmp_path)
    path.write_bytes(canonical)
    hashes.pop("error_analysis.json")
    write(manifest, {"aggregate_sha256": hashes})
    with pytest.raises(ValueError, match="Unexpected aggregate checksum inventory"):
        verify_aggregates(tmp_path)


def test_phase06c_seals_and_deterministic_serialization(tmp_path):
    base = ROOT / "artifacts/models/phase06c"
    canonical_dir = tmp_path / "canonical"
    canonical_dir.mkdir()
    for filename, (canonical_sha, legacy_sha) in PHASE06C_SEALS.items():
        original = (base / filename).read_bytes()
        path = canonical_dir / filename
        write_audit_json(path, json.loads(original))
        canonical, legacy = audit_representations(path)
        assert original in (canonical, legacy)
        assert b"\r" not in canonical
        assert canonical.endswith(b"\n") and not canonical.endswith(b"\n\n")
        assert file_sha256(path) == canonical_sha
        assert json.loads(legacy) == json.loads(canonical)
        duplicate = tmp_path / filename
        write_audit_json(duplicate, json.loads(canonical))
        assert duplicate.read_bytes() == canonical
        assert file_sha256(duplicate) == canonical_sha
        duplicate.write_bytes(legacy)
        assert file_sha256(duplicate) == legacy_sha
        verify_audit_reproduction(path, duplicate)
        with pytest.raises(ValueError, match="Unapproved canonical"):
            audit_representations(duplicate)


def test_frozen_selection_references_reject_tampering(tmp_path, monkeypatch):
    original = ROOT / "artifacts/models/phase06c" / SELECTION_NAME
    path = tmp_path / SELECTION_NAME
    write_audit_json(path, json.loads(original.read_bytes()))
    canonical_sha, historical_sha = PHASE06C_SEALS[SELECTION_NAME]
    verify_selection_reference(path, canonical_sha)
    verify_selection_reference(path, historical_sha)
    with pytest.raises(ValueError, match="Unapproved inference"):
        verify_selection_reference(path, "0" * 64)
    altered = tmp_path / "altered"
    altered.mkdir()
    changed = altered / SELECTION_NAME
    changed.write_bytes(path.read_bytes().replace(b"0.5", b"0.4", 1))
    with pytest.raises(ValueError, match="Unapproved canonical"):
        verify_selection_reference(changed, historical_sha)
    with pytest.raises(ValueError, match="reproduction differs"):
        verify_audit_reproduction(path, changed)
    monkeypatch.setitem(PHASE06C_SEALS, SELECTION_NAME, (canonical_sha, "0" * 64))
    with pytest.raises(ValueError, match="mapping is invalid"):
        verify_selection_reference(path, "0" * 64)
