import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts.verify_phase10 import archive, public


def test_public_evidence():
    public()
    root = Path("artifacts/phase10")
    raw = (root / "manifest.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert (root / "checksums.sha256").read_bytes() == f"{digest}  manifest.json\n".encode()
    manifest = json.loads(raw)
    assert manifest["baseline"] == "4d7dbb6f78427117b077306adf97bd150946fee8"
    assert raw == (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    assert set(manifest["sha256"]) == {
        "artifacts/phase10/inventory.json",
        "artifacts/phase10/coverage.json",
        "locks/windows-py312.txt",
        "artifacts/evaluation/phase09/demo_manifest.json",
        "artifacts/evaluation/phase07/evaluation_manifest.json",
        "artifacts/evaluation/phase08/evaluation_manifest.json",
        "artifacts/data/split_manifest.json",
    }
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name


@pytest.mark.parametrize("extra", [True, False])
def test_reject_unlisted_or_corrupt_recovery_member(tmp_path, extra, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "recovery.zip"
    expected = hashlib.sha256(b"approved").hexdigest()
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("transfer_manifest.json", json.dumps({"files": {"state": expected}}))
        bundle.writestr("state", b"approved" if extra else b"altered")
        if extra:
            bundle.writestr("unexpected", b"")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        archive(path, hashlib.sha256(before).hexdigest())
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_reject_untrusted_archive_before_parsing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "recovery.zip"
    path.write_bytes(b"invalid archive")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        archive(path, "0" * 64)


def test_reject_unsafe_listed_member(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "recovery.zip"
    files = {"../state": hashlib.sha256(b"data").hexdigest()}
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("transfer_manifest.json", json.dumps({"files": files}))
        bundle.writestr("../state", b"data")
    with pytest.raises(ValueError, match="archive member name"):
        archive(path, hashlib.sha256(path.read_bytes()).hexdigest())
