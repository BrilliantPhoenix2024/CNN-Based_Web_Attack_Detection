"""Lightweight Phase 09 regression tests using public manifests and mock estimators."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import demo_inference
from scripts.verify_inference_demo import configuration
from src.models import inference
from src.models.demo_examples import EXAMPLES
from src.models.inference_registry import DEFAULT, ArtifactError, Registry, checked_path


def test_registry_frozen_inventory():
    registry = Registry()
    assert len(registry.models) == 10
    assert len(registry.roles) == 8
    assert (
        registry.roles["A_200_best_validation"]
        == registry.roles["A_400_best_validation"]
        == DEFAULT
    )
    assert (
        registry.roles["D_200_best_validation"] == registry.roles["D_400_best_validation"] == "D-17"
    )
    assert registry.select("D_forest").parameters == {
        "n_estimators": 40,
        "max_depth": 8,
        "min_samples_leaf": 8,
    }
    assert registry.select(DEFAULT).artifact.as_posix().endswith("CNN-A-400/epoch-102.keras")
    assert registry.select(DEFAULT).track == "A"
    assert registry.select("D-17").track == "D"
    assert configuration(registry)["configuration"]["default"] == DEFAULT
    with pytest.raises(ArtifactError, match="Unknown"):
        registry.select("unexpected.keras")


def test_artifact_checks(tmp_path):
    digest = hashlib.sha256(b"approved").hexdigest()
    relative = Path("nested/model.keras")
    with pytest.raises(ArtifactError, match="Missing"):
        checked_path(tmp_path, relative, (digest,))
    (tmp_path / "nested").mkdir()
    (tmp_path / relative).write_bytes(b"approved")
    assert checked_path(tmp_path, relative, (digest,)) == tmp_path / relative
    (tmp_path / relative).write_bytes(b"other")
    with pytest.raises(ArtifactError, match="mismatch"):
        checked_path(tmp_path, relative, (digest,))
    with pytest.raises(ArtifactError, match="Unexpected"):
        checked_path(tmp_path, Path("../model.keras"), (digest,))


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"", "Enter an HTTP request"),
        ("GET /\n\n", "blank line"),
        ("GET / HTTP/1.1\n\n", "Host"),
        ("GET / HTTP/1.1\nHost: example.com\n", "blank line"),
        (b"\xff", "UTF-8"),
        ("\ud800", "UTF-8"),
        pytest.param("a" * 65537, "exceeds", id="oversized"),
        (b"GET / HTTP/1.0\n\n\x00", "control"),
        ("POST / HTTP/1.0\nContent-Length: 4\n\nx=1", "byte count"),
        ("POST / HTTP/1.0\nTransfer-Encoding: chunked\n\n", "unsupported"),
    ],
)
def test_invalid_capture(raw, message):
    with pytest.raises(inference.InputError, match=message):
        inference.request_tokens(raw)


def test_capture_uses_frozen_feature_semantics():
    raw = EXAMPLES["form"][1]
    tokens = inference.request_tokens(raw)
    assert tokens == inference.request_tokens(raw.replace("\n", "\r\n"))
    assert "target:base:/feedback" in tokens
    assert "body:name:message" in tokens
    assert all("method:" not in token and "example.com" not in token for token in tokens)


@pytest.mark.parametrize(
    ("score", "label"),
    [(0, "Normal"), (0.5, "Normal"), (0.50000001, "Anomalous"), (1, "Anomalous")],
)
def test_threshold(score, label):
    assert inference.classify(score) == label


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), float("inf")])
def test_bad_score(score):
    with pytest.raises(ArtifactError, match="invalid anomaly score"):
        inference.classify(score)


def test_reversed_positive_class_and_sparse_representation():
    model = Registry().select("A_forest")
    encoder = SimpleNamespace(indices=lambda _: (0, 7), index={"known": 7})
    row, metadata = inference.representation(model, encoder, ("known", "fresh"))
    assert row.shape == (1, 34000) and row.nnz == 2 and row[0, 7] == 1
    assert metadata["oov_occurrences"] == 1 and metadata["active_cells"] == 2
    estimator = SimpleNamespace(classes_=[1, 0], predict_proba=lambda _: [[0.8, 0.2]])
    assert inference.predict(estimator, model.family, row) == 0.8
    with pytest.raises(ArtifactError, match="Expected classes"):
        inference.positive_column(SimpleNamespace(classes_=[1, 2]))


def test_model_inference_mode_and_cache(monkeypatch):
    registry = Registry()
    monkeypatch.setattr(registry, "artifact", lambda identifier: Path(identifier))
    cnn = Mock(return_value=np.array([[0.5]], dtype=np.float32))
    encoder = Mock()
    encoder.indices.return_value = (4,)
    encoder.index = {}
    load_encoder = Mock(return_value=encoder)
    load_model = Mock(return_value=cnn)
    monkeypatch.setattr(inference, "load_encoder", load_encoder)
    monkeypatch.setattr(inference, "load_estimator", load_model)
    service = inference.Inference(registry)
    for identifier in (DEFAULT, DEFAULT, "D-17"):
        result = service.analyze(identifier, EXAMPLES["browse"][1])
        assert result.predicted_class == "Normal"
        assert result.features["dimensions"] == [200, 170, 1]
        assert cnn.call_args.kwargs == {"training": False}
        assert cnn.call_args.args[0]["binary_http_matrix"].shape == (1, 200, 170, 1)
    assert [call.args[1] for call in load_encoder.call_args_list] == ["A", "D"]
    assert load_model.call_count == 2
    assert service._active[0] == "D-17"
    assert result.features["hashing"]["seed"] == 42


def fake_result():
    return inference.Result(
        DEFAULT,
        "a" * 64,
        "Normal",
        0.5,
        0.5,
        {"token_count": 1, "active_cells": 1, "density": 1 / 34000},
        {"inference": 1.0},
    )


def test_cli_json_and_exit_codes(monkeypatch, capsys):
    monkeypatch.setattr(demo_inference.Inference, "analyze", Mock(return_value=fake_result()))
    assert demo_inference.main(["analyze", "--example", "browse", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == asdict(fake_result())
    assert demo_inference.main(["analyze", "--file", "missing.txt"]) == 3
    with pytest.raises(SystemExit) as exc:
        demo_inference.main(["analyze"])
    assert exc.value.code == 2


def test_manifest_canonical_serialization(tmp_path):
    from src.training.audit_artifacts import write_audit_json

    path = tmp_path / "manifest.json"
    data = configuration(Registry())
    write_audit_json(path, data)
    first = path.read_bytes()
    write_audit_json(path, data)
    assert first == path.read_bytes()
    assert b"\r" not in first and first.endswith(b"}\n")
    assert json.loads(first) == data


def test_streamlit_widget_smoke(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(Registry, "artifact", lambda _, identifier: Path(identifier))
    monkeypatch.setattr(inference.Inference, "analyze", Mock(return_value=fake_result()))
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "scripts/streamlit_inference.py")
    )
    app.run()
    assert not app.exception
    app.button[0].click().run()
    assert app.text_area[0].value == EXAMPLES["browse"][1]
    app.button[2].click().run()
    assert app.metric[0].value == "Normal"
    app.selectbox[0].select("D_forest").run()
    assert not any(metric.label == "Predicted class" for metric in app.metric)
    app.button[1].click().run()
    assert app.text_area[0].value == ""
