"""Read the sealed development-only training inputs."""

import numpy as np

from src.features.equivalence import read_sparse
from src.features.oov_protocol import SPLIT_SHA256
from src.training.batch_loader import DEVELOPMENT, SparsePartition
from src.training.transfer import verify_tree

KIND = "phase06b-development"
TRACKS = ("A", "D")
COUNTS = {"train": 34728, "validation": 5789}
MODEL_SHA256 = "d139eb668f23ea1ee0312d9ba58fe33c3b2dd81e71c994ce87572aa27199499f"


def development_names() -> set[str]:
    return {f"development/{part}_labels.npz" for part in DEVELOPMENT} | {
        f"development/{track}/{part}_sparse.npz" for track in TRACKS for part in DEVELOPMENT
    }


def verify_development(root):
    manifest = verify_tree(root, KIND)
    meta = manifest["metadata"]
    actual = {
        path.relative_to(root).as_posix()
        for path in (root / "development").rglob("*")
        if path.is_file()
    }
    if (
        actual != development_names()
        or {name for name in manifest["files"] if name.startswith("development/")} != actual
        or meta["split_sha256"] != SPLIT_SHA256
        or meta["model_sha256"] != MODEL_SHA256
        or meta["counts"] != COUNTS
        or set(meta["encoder_sha256"]) != set(TRACKS)
    ):
        raise ValueError("Unexpected frozen development bundle")
    return manifest


def load_partition(root, track: str, partition: str) -> SparsePartition:
    if track not in TRACKS or partition not in DEVELOPMENT:
        raise ValueError("Only frozen Track A/D train and validation are available")
    directory = root / "development"
    with np.load(directory / f"{partition}_labels.npz", allow_pickle=False) as metadata:
        if set(metadata.files) != {"labels"}:
            raise ValueError("Unexpected development metadata")
        labels = metadata["labels"].astype(np.float32)
    count = COUNTS[partition]
    offsets, positions = read_sparse(directory / track / f"{partition}_sparse.npz", count)
    return SparsePartition(partition, offsets, positions, np.arange(count), labels)
