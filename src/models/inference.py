"""Shared CPU-only inference for inert, synthetic HTTP capture text."""

import os
import unicodedata
from dataclasses import dataclass
from threading import Lock
from time import perf_counter

import numpy as np

from src.features.matrix_encoder import MatrixEncoder, densify
from src.features.oov_protocol import load_frozen
from src.features.vocabulary import POSITIONS, SHAPE, Vocabulary
from src.models.inference_registry import (
    FEATURES,
    THRESHOLD,
    ArtifactError,
    checked_path,
    verified_json,
)
from src.preprocessing.http_parser import DEFAULT_MAX_REQUEST_BYTES, parse_http
from src.preprocessing.tokenizer import tokenize

MAX_BYTES = DEFAULT_MAX_REQUEST_BYTES
LABELS = ("Normal", "Anomalous")


class InputError(ValueError):
    """Unsupported or invalid inert request text."""


def request_tokens(raw):
    if isinstance(raw, str):
        if len(raw) > MAX_BYTES:
            raise InputError("Request exceeds 65,536 bytes")
        try:
            raw = raw.encode("utf-8")
        except UnicodeEncodeError:
            raise InputError("Request must be valid UTF-8") from None
    if len(raw) > MAX_BYTES:
        raise InputError("Request exceeds 65,536 bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise InputError("Request must be valid UTF-8") from None
    if not text.strip():
        raise InputError("Enter an HTTP request")
    if any(
        unicodedata.category(char) in {"Cc", "Cf"} and char not in "\r\n\t" for char in text
    ) or "\r" in text.replace("\r\n", ""):
        raise InputError("Request contains an unexpected control character")
    try:
        request = parse_http(raw, MAX_BYTES)
    except ValueError:
        raise InputError(
            "Use an HTTP/1.0 or HTTP/1.1 request line and a blank line after headers"
        ) from None
    hosts = [value.strip() for key, value in request.headers if key.lower() == b"host"]
    if len(hosts) > 1 or (request.version == b"HTTP/1.1" and (not hosts or not hosts[0])):
        raise InputError("HTTP/1.1 requires a single nonempty Host header")
    lengths = [value.strip() for key, value in request.headers if key.lower() == b"content-length"]
    if any(key.lower() == b"transfer-encoding" for key, _ in request.headers):
        raise InputError("Transfer-Encoding is unsupported; supply an unchunked capture")
    if lengths and (
        len(lengths) != 1
        or not lengths[0].isdigit()
        or lengths[0].lstrip(b"0") != str(len(request.body)).encode().lstrip(b"0")
    ):
        raise InputError("Content-Length must match the capture body byte count")
    return tokenize(request)


def load_encoder(root, track, fingerprint):
    if track == "A":
        metadata = verified_json(root, FEATURES / "feature_metadata.json", fingerprint)
        path = checked_path(
            root, FEATURES / "local/run-a/vocabulary.json", (metadata["vocabulary_sha256"],)
        )
        return MatrixEncoder(Vocabulary.load(path))
    if track != "D":
        raise ArtifactError("Unknown frozen encoder")
    directory = FEATURES / "remediation"
    checked_path(root, directory / "selected_encoder.json", (fingerprint,))
    encoder, decision = load_frozen(root / directory, root / "configs/oov_experiments.yaml")
    if decision["candidate"] != "D" or decision["selected_encoder_sha256"] != fingerprint:
        raise ArtifactError("Track D encoder provenance differs")
    return encoder


def load_estimator(path, model, model_sha256, root):
    if model.family == "cnn":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import tensorflow as tf

        from src.models.configuration import load_cnn_configuration
        from src.models.model_factory import load_model

        if load_cnn_configuration(root / "configs/cnn.yaml").fingerprint != model_sha256:
            raise ArtifactError("CNN configuration fingerprint differs")
        with tf.device("/CPU:0"):
            estimator = load_model(path, compile_model=False)
        if (
            estimator.count_params() != 8620545
            or estimator.layers[-1].activation != tf.keras.activations.sigmoid
        ):
            raise ArtifactError("CNN architecture differs from the approved classifier")
        return estimator

    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    estimator = joblib.load(path)
    expected_type = {"forest": RandomForestClassifier, "logistic": LogisticRegression}[model.family]
    if (
        type(estimator) is not expected_type
        or estimator.n_features_in_ != POSITIONS
        or any(estimator.get_params()[key] != value for key, value in model.parameters.items())
    ):
        raise ArtifactError("Classical model configuration differs")
    positive_column(estimator)
    return estimator


def positive_column(estimator):
    classes = list(estimator.classes_)
    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ArtifactError("Expected classes 0 (Normal) and 1 (Anomalous)")
    return classes.index(1)


def representation(model, encoder, tokens):
    positions = encoder.indices(tokens)
    features = {
        "encoder": model.track,
        "encoder_sha256": model.encoder_sha256,
        "token_count": len(tokens),
        "dimensions": list(SHAPE) if model.family == "cnn" else [POSITIONS],
        "active_cells": len(positions),
        "density": len(positions) / POSITIONS,
    }
    if model.track == "A":
        features["oov_occurrences"] = sum(token not in encoder.index for token in tokens)
        features["oov_position"] = 0
    else:
        features["hashing"] = {"algorithm": "blake2b_64_keyed", "seed": 42, "buckets": POSITIONS}
    if model.family == "cnn":
        return densify((positions,), dtype="float32"), features
    from scipy.sparse import csr_matrix

    row = csr_matrix(
        (np.ones(len(positions), dtype=np.float32), np.asarray(positions), (0, len(positions))),
        shape=(1, POSITIONS),
    )
    return row, features


def predict(estimator, family, row):
    if family == "cnn":
        import tensorflow as tf

        with tf.device("/CPU:0"):
            output = np.asarray(estimator({"binary_http_matrix": row}, training=False))
        if output.shape != (1, 1):
            raise ArtifactError("CNN returned an unexpected output shape")
        return output[0, 0]
    output = np.asarray(estimator.predict_proba(row))
    if output.shape != (1, 2):
        raise ArtifactError("Classical model returned an unexpected output shape")
    return output[0, positive_column(estimator)]


def classify(score):
    score = float(score)
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ArtifactError("Model returned an invalid anomaly score")
    return LABELS[int(score > THRESHOLD)]


@dataclass(frozen=True)
class Result:
    model: str
    model_sha256: str
    predicted_class: str
    anomaly_score: float
    threshold: float
    features: dict
    milliseconds: dict


class Inference:
    """Hold one verified model/encoder pair, with serialized access for shared UI sessions."""

    def __init__(self, registry):
        self.registry = registry
        self._active = None
        self._lock = Lock()

    def _infer(self, model, tokens, parse_ms):
        start = perf_counter()
        if self._active is None or self._active[0] != model.identifier:
            self._active = None
            path = self.registry.artifact(model.identifier)
            encoder = load_encoder(self.registry.root, model.track, model.encoder_sha256)
            estimator = load_estimator(
                path, model, self.registry.lineage["model_sha256"], self.registry.root
            )
            self._active = (model.identifier, encoder, estimator)
        else:
            _, encoder, estimator = self._active
        load_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        row, features = representation(model, encoder, tokens)
        prep_ms = (perf_counter() - start) * 1000 + parse_ms
        start = perf_counter()
        score = float(predict(estimator, model.family, row))
        inference_ms = (perf_counter() - start) * 1000
        return Result(
            model.identifier,
            model.sha256,
            classify(score),
            score,
            model.threshold,
            features,
            {
                "model_and_encoder_load": load_ms,
                "preprocessing": prep_ms,
                "inference": inference_ms,
            },
        )

    def analyze(self, identifier, raw):
        model = self.registry.select(identifier)
        start = perf_counter()
        tokens = request_tokens(raw)
        parse_ms = (perf_counter() - start) * 1000
        with self._lock:
            try:
                return self._infer(model, tokens, parse_ms)
            except (OSError, ValueError, ImportError, RuntimeError) as exc:
                if isinstance(exc, ArtifactError):
                    raise
                raise ArtifactError(
                    "Approved model failed to load or run. Check local artifacts and dependencies."
                ) from exc
