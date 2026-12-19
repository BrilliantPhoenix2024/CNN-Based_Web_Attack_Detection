"""Read-only checks on frozen evidence. Run from repository root."""

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from scripts.report_phase07 import score_metrics, verify_aggregates
from scripts.report_phase08 import verify
from src.models.inference_registry import SEALS, checked_path
from src.training.audit_artifacts import (
    PHASE06C_SEALS,
    audit_representations,
    verify_selection_reference,
)

ROOT = Path("artifacts")
E = ROOT / "evaluation"
C = ROOT / "models/phase06c"


def read(path):
    return json.loads(path.read_bytes())


def require(ok, where):
    if not ok:
        raise ValueError(f"Evidence differs at {where}")


def seal(path, expected):
    checked_path(Path.cwd(), path, (expected,))


def archive(path, expected):
    seal(path, expected)
    with zipfile.ZipFile(path) as z:
        files = json.loads(z.read("transfer_manifest.json"))["files"]
        require(
            len(z.namelist()) == len(files) + 1
            and set(z.namelist()) == set(files) | {"transfer_manifest.json"},
            path,
        )
        for name, digest in files.items():
            require(
                name not in ("", ".", "..") and not any(c in name for c in "/\\:"),
                "archive member name",
            )
            with z.open(name) as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, name)
        return len(files)


def public():
    # Anchor the aggregate lists before trusting any filenames or digests in them.
    for directory, expected in SEALS.items():
        seal(directory / "evaluation_manifest.json", expected)
    seal(
        ROOT / "data/split_manifest.json",
        read(E / "phase07/evaluation_manifest.json")["split_sha256"],
    )
    with tempfile.TemporaryDirectory() as tmp:
        for name, (canonical, historical) in PHASE06C_SEALS.items():
            raw = (C / name).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            require(digest in (canonical, historical), name)
            copy = Path(tmp) / name
            if digest == historical:
                print(name, "verified historical CRLF, checking canonical counterpart")
                copy.write_bytes(raw.replace(b"\r\n", b"\n"))
            else:
                copy.write_bytes(raw)
            require(raw in audit_representations(copy), name)
        verify_selection_reference(
            Path(tmp) / "final_checkpoint_selection.json",
            read(E / "phase07/evaluation_manifest.json")["selection_manifest_sha256"],
        )
    verify_aggregates(E / "phase07")
    verify(E / "phase08")
    seal(
        E / "phase09/demo_manifest.json",
        "eecbeb3cbf82c0ea8915de6fdcb1b35f277a1d8e31e813561ae5da73d13b3905",
    )


def frozen():
    public()
    seven = read(E / "phase07/evaluation_manifest.json")
    dataset = ROOT / "data/dataset_manifest.json"
    seal(dataset, seven["dataset_manifest_sha256"])
    source = read(dataset)["input"]
    seal(Path("data/raw/scully-raw-v02") / source["name"], source["sha256"])
    split = ROOT / "data/split_manifest.json"
    seal(split, read(ROOT / "data/split_integrity_report.json")["manifest_sha256"])
    ids = read(split)["membership"]
    previous = {"A": [], "D": []}
    for n in range(100, 401, 100):
        for t, row in read(C / f"segment_{n}_audit.json")["tracks"].items():
            h = row["history"]
            require(
                h[: n - 100] == previous[t]
                and len(h) == n
                and all(
                    r["epoch"] == i and r["optimizer_iterations"] == 1086 * i
                    for i, r in enumerate(h, 1)
                ),
                (n, t),
            )
            previous[t] = h
            path = ROOT / f"models/local/phase06c/segment-{n}/archives/CNN-{t}-400.zip"
            print(path, archive(path, row["archive_sha256"]), flush=True)
    for model in read(E / "phase09/demo_manifest.json")["models"].values():
        seal(Path(model["artifact"]), model["sha256"])
    eight = read(E / "phase08/evaluation_manifest.json")
    labels = {}
    for phase, part, digests, metrics, pattern in [
        (
            "phase07",
            "test",
            {k: v["prediction_sha256"] for k, v in seven["unique"].items()},
            read(E / "phase07/evaluation_metrics.json")["unique"],
            "{}.npz",
        ),
        (
            "phase08",
            "test",
            eight["primary_prediction_sha256"],
            read(E / "phase08/baseline_metrics.json")["test"],
            "{}_test.npz",
        ),
        (
            "phase08",
            "quarantine",
            eight["quarantine_prediction_sha256"],
            read(E / "phase08/quarantine_analysis.json")["cnn"],
            "quarantine_{}.npz",
        ),
    ]:
        require(set(metrics) == set(digests), part)
        for k, digest in digests.items():
            path = E / "local" / phase / pattern.format(k)
            seal(path, digest)
            with np.load(path, allow_pickle=False) as a:
                y = a["labels"]
                require(
                    np.array_equal(a["ids"], ids[part])
                    and np.array_equal(labels.setdefault(part, y), y),
                    path,
                )
                actual = score_metrics(y, a["scores"])[0]
                expected = metrics[k] if phase == "phase07" else metrics[k]["metrics"]
                require(all(expected[key] == v for key, v in actual.items()), path)
                print(path, len(actual), "exact", flush=True)


if __name__ == "__main__":
    frozen()
