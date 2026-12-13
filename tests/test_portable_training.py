"""Check checkpoint recovery, selected budgets, and integrity of transport."""

import hashlib
from zipfile import ZipFile

import pytest

from src.data.loader import file_sha256
from src.training.portable_data import development_names, load_partition
from src.training.run_store import RunStore, run_lock
from src.training.transfer import MANIFEST, pack, unpack


class Checkpoint:
    def __init__(self):
        self.optimizer = self
        self.iterations = self
        self.step = 0

    def numpy(self):
        return self.step

    def save(self, path):
        path.write_text(str(self.step), encoding="ascii")


def test_recover_orphan_and_preserve_budget_and_earliest_best(tmp_path):
    identity = {"budgets": [2, 5], "epochs": 5, "steps": 2}
    model = Checkpoint()
    store = RunStore(tmp_path, identity)
    store.checkpoint(1).write_bytes(b"interrupted before commit marker")
    for epoch, accuracy in enumerate([0.6, 0.6, 0.7, 0.7, 0.1], 1):
        model.step = epoch * 2
        store.commit(
            model,
            {
                "loss": 0.4,
                "accuracy": 0.5,
                "val_loss": 0.4,
                "val_accuracy": accuracy,
                "seconds": 0.5,
            },
            memory={},
        )
        store = RunStore(tmp_path, identity)
    assert store.best_epoch(2) == 1
    assert store.best_epoch(5) == 3
    assert store.checkpoint(2).read_bytes() == b"4"
    assert store.checkpoint(5).read_bytes() == b"10"
    store.checkpoint(2).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="epoch 2"):
        RunStore(tmp_path, identity)


def test_run_lock_and_explicit_recovery(tmp_path):
    with run_lock(tmp_path, False):
        with pytest.raises(FileExistsError), run_lock(tmp_path, False):
            pytest.fail("A second writer entered a live run")
    (tmp_path / "active.lock").write_text("stale", encoding="utf-8")
    with run_lock(tmp_path, True):
        assert len(list(tmp_path.glob("recovered-lock-*.txt"))) == 1
    assert not (tmp_path / "active.lock").exists()


def test_transfer_round_trip_checksums_and_paths(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"request-free test fixture")
    archive = tmp_path / "archive.zip"
    digest = pack(archive, {"nested/file": source}, {"kind": "unit"})
    duplicate = tmp_path / "duplicate.zip"
    assert pack(duplicate, {"nested/file": source}, {"kind": "unit"}) == digest
    with pytest.raises(ValueError, match="SHA-256"):
        unpack(archive, tmp_path / "failed", "0" * 64, "unit")
    manifest = unpack(archive, tmp_path / "restored", digest, "unit")
    assert manifest["files"]["nested/file"] == file_sha256(source)
    assert (tmp_path / "restored/nested/file").read_bytes() == source.read_bytes()
    attack = tmp_path / "bad.zip"
    payload = hashlib.sha256(b"no").hexdigest()
    with ZipFile(attack, "w") as zipped:
        zipped.writestr("../outside", "no")
        zipped.writestr(
            MANIFEST, f'{{"metadata":{{"kind":"unit"}},"files":{{"../outside":"{payload}"}}}}'
        )
    with pytest.raises(ValueError, match="Unsafe archive"):
        unpack(attack, tmp_path / "failed", file_sha256(attack), "unit")
    assert not (tmp_path / "failed").exists()
    assert not (tmp_path / "outside").exists()


def test_development_has_no_test_or_quarantine(tmp_path):
    for partition in ("test", "quarantine"):
        assert not any(partition in path for path in development_names())
        with pytest.raises(ValueError, match="train and validation"):
            load_partition(tmp_path, "A", partition)
    assert len(development_names()) == 6
