"""Resolve the approved model inventory and verify its local artifacts."""

import json
from dataclasses import dataclass
from pathlib import Path

from src.data.loader import file_sha256
from src.training.audit_artifacts import PHASE06C_SEALS, SELECTION_NAME

ROOT = Path(__file__).resolve().parents[2]
THRESHOLD = 0.5
DEFAULT = "A-102"
FEATURES = Path("artifacts/features")
PHASE06 = Path("artifacts/models/phase06c")
PHASE07 = Path("artifacts/evaluation/phase07")
PHASE08 = Path("artifacts/evaluation/phase08")
CNN_LOCAL = Path("artifacts/models/local/phase06c/segment-400")
CLASSICAL_LOCAL = Path("artifacts/evaluation/local/phase08")
SEALS = {
    PHASE07: "98bef1c08c70e1188c0d198a1b52b5f483b17784a573404b0237371a85e9d67e",
    PHASE08: "8a3a1f176b99c7742825fcbfe22f81ed622f1debfa46fda2e64e45cee853553d",
}
ROLES = ("200_fixed_epoch", "200_best_validation", "400_fixed_epoch", "400_best_validation")
EPOCHS = {"A": (200, 102, 400, 102), "D": (200, 17, 400, 17)}
PARAMETERS = {
    "logistic": {"C": 10.0},
    "forest": {"n_estimators": 40, "max_depth": 8, "min_samples_leaf": 8},
}


class ArtifactError(ValueError):
    """Missing or invalid approved artifact."""


def checked_path(root, relative, hashes):
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()) or path.resolve() != path.absolute():
        raise ArtifactError(f"Unexpected artifact location: {relative.as_posix()}")
    if not path.is_file():
        raise ArtifactError(f"Missing approved artifact: {relative.as_posix()}")
    if file_sha256(path) not in hashes:
        raise ArtifactError(f"SHA-256 mismatch: {relative.as_posix()}")
    return path


def verified_json(root, relative, *hashes):
    return json.loads(checked_path(root, relative, hashes).read_bytes())


@dataclass(frozen=True)
class Model:
    identifier: str
    name: str
    family: str
    track: str
    epoch: int | None
    artifact: Path
    sha256: str
    encoder_sha256: str
    metrics_path: Path
    metrics: dict
    roles: tuple[str, ...] = ()
    parameters: dict | None = None
    threshold: float = THRESHOLD


class Registry:
    def __init__(self, root=ROOT):
        self.root = root.resolve()
        selection = verified_json(
            self.root, PHASE06 / SELECTION_NAME, *PHASE06C_SEALS[SELECTION_NAME]
        )
        self.lineage = selection["input_lineage"]
        fingerprints = self.lineage["encoder_sha256"]
        self.manifests = {
            directory: verified_json(self.root, directory / "evaluation_manifest.json", seal)
            for directory, seal in SEALS.items()
        }
        m7, m8 = self.manifests[PHASE07], self.manifests[PHASE08]
        protocol = verified_json(
            self.root, PHASE08 / "experimental_protocol.json", m8["protocol_sha256"]
        )
        if (
            selection["classification_threshold"] != THRESHOLD
            or m7["threshold"] != THRESHOLD
            or m7["selection_manifest_sha256"] not in PHASE06C_SEALS[SELECTION_NAME]
            or m8["phase07_manifest_sha256"] != SEALS[PHASE07]
            or protocol["phase07_manifest_sha256"] != SEALS[PHASE07]
            or protocol["positive"] != 1
            or protocol["rule"] != "score > 0.5"
            or protocol["lineage"] != self.lineage
            or m7["split_sha256"] != self.lineage["split_sha256"]
            or m8["split_sha256"] != self.lineage["split_sha256"]
        ):
            raise ArtifactError("Frozen inference provenance differs")
        cnn_path = PHASE07 / "evaluation_metrics.json"
        cnn = verified_json(self.root, cnn_path, m7["aggregate_sha256"][cnn_path.name])["unique"]
        classical_path = PHASE08 / "baseline_metrics.json"
        classical = verified_json(
            self.root, classical_path, m8["aggregate_sha256"][classical_path.name]
        )
        if classical["selection"]["protocol_sha256"] != m8["protocol_sha256"]:
            raise ArtifactError("Classical selection provenance differs")
        models = {}
        self.roles = {}
        for track, epochs in EPOCHS.items():
            for role, epoch in zip(ROLES, epochs, strict=True):
                self.roles[f"{track}_{role}"] = f"{track}-{epoch}"
            for epoch in dict.fromkeys(epochs):
                identifier = f"{track}-{epoch}"
                roles = tuple(role for role, key in self.roles.items() if key == identifier)
                path = CNN_LOCAL / f"CNN-{track}-400/epoch-{epoch:03d}.keras"
                checkpoint = m7["unique"][identifier]
                if (
                    checkpoint["path"] != path.as_posix()
                    or checkpoint["epoch"] != epoch
                    or any(
                        any(
                            checkpoint[k] != v
                            for k, v in selection["tracks"][track][role[2:]].items()
                        )
                        for role in roles
                    )
                ):
                    raise ArtifactError(f"Checkpoint provenance differs: {identifier}")
                models[identifier] = Model(
                    identifier,
                    f"Track {track} CNN · epoch {epoch}",
                    "cnn",
                    track,
                    epoch,
                    path,
                    checkpoint["sha256"],
                    fingerprints[track],
                    cnn_path,
                    cnn[identifier],
                    roles,
                )
            for family, parameters in PARAMETERS.items():
                identifier = f"{track}_{family}"
                row = classical["selection"]["selected"][identifier]
                if (
                    row["track"] != track
                    or row["family"] != family
                    or row["file"] != f"{identifier}.joblib"
                    or row["candidates"][row["grid_index"]]["configuration"] != parameters
                ):
                    raise ArtifactError(f"Classical model provenance differs: {identifier}")
                label = {"logistic": "Logistic Regression", "forest": "Random Forest"}[family]
                models[identifier] = Model(
                    identifier,
                    f"Track {track} {label}",
                    family,
                    track,
                    None,
                    CLASSICAL_LOCAL / row["file"],
                    row["sha256"],
                    fingerprints[track],
                    classical_path,
                    classical["test"][identifier]["metrics"],
                    parameters=parameters,
                )
        if self.roles != m7["roles"] or set(cnn) != set(m7["unique"]) or len(models) != 10:
            raise ArtifactError("Unexpected frozen model inventory")
        self.models = models

    def select(self, identifier):
        try:
            return self.models[identifier]
        except KeyError:
            raise ArtifactError(f"Unknown approved model: {identifier}") from None

    def artifact(self, identifier):
        model = self.select(identifier)
        return checked_path(self.root, model.artifact, (model.sha256,))

    def inventory(self):
        for model in self.models.values():
            try:
                self.artifact(model.identifier)
            except (ArtifactError, OSError) as exc:
                yield model, str(exc)
            else:
                yield model, None
