"""Load frozen sparse evaluation-independent data into bounded float32 batches."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.split_dataset import ROOT
from src.data.loader import file_sha256
from src.features.dataset_pipeline import PREPROCESSING
from src.features.equivalence import read_sparse
from src.features.matrix_encoder import densify
from src.features.oov_protocol import EXPERIMENT, FEATURE_ROOT, load_frozen, verify_inputs
from src.features.vocabulary import POSITIONS, SHAPE

DEVELOPMENT = ("train", "validation")


@dataclass(frozen=True)
class SparsePartition:
    partition: str
    offsets: np.ndarray
    positions: np.ndarray
    sample_ids: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        count = len(self.sample_ids)
        if self.partition not in DEVELOPMENT:
            raise ValueError("Phase 05 loaders permit training and validation only")
        if (
            self.labels.shape != (count,)
            or not np.isin(self.labels, [0, 1]).all()
            or np.unique(self.sample_ids).size != count
            or self.offsets.shape != (count + 1,)
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.positions)
            or np.any(self.offsets[1:] < self.offsets[:-1])
            or np.any(self.positions >= POSITIONS)
            or np.any(self.positions < 0)
        ):
            raise ValueError("Invalid sparse rows or sample-label alignment")
        for low, high in zip(self.offsets[:-1], self.offsets[1:], strict=True):
            row = self.positions[low:high]
            if np.any(row[1:] <= row[:-1]):
                raise ValueError("Sparse row must contain unique sorted positions")


def verify_feature_seals(preprocessed: Path) -> dict:
    split = verify_inputs(preprocessed)
    public = FEATURE_ROOT / "remediation"
    for line in (public / "checksums.sha256").read_text().splitlines():
        digest, name = line.split()
        if file_sha256(public / name) != digest:
            raise ValueError(f"Remediation artifact changed: {name}")
    _, decision = load_frozen(public, EXPERIMENT)
    audit = json.loads((public / "independent_audit.json").read_bytes())
    original = json.loads((FEATURE_ROOT / "encoding_manifest.json").read_bytes())
    if (
        decision["candidate"] != "D"
        or audit["selected_encoder_sha256"] != decision["selected_encoder_sha256"]
        or audit["split_sha256"] != decision["split_sha256"]
        or original["shape"] != list(SHAPE)
        or audit["selected"]["unique_source_groups"] != 61065
        or audit["selected"]["sample_overlap"] != 0
        or audit["selected"]["source_group_overlap"] != 0
        or decision["split_sha256"] != file_sha256(ROOT / "artifacts/data/split_manifest.json")
    ):
        raise ValueError("Unexpected frozen feature lineage")
    for partition, members in split["membership"].items():
        selected = audit["selected"]["partitions"][partition]
        baseline = original["partitions"][partition]
        if (
            selected["requests"] != len(members)
            or baseline["requests"] != len(members)
            or file_sha256(FEATURE_ROOT / "local/oov-independent" / selected["file"])
            != selected["sha256"]
            or file_sha256(FEATURE_ROOT / "local/run-a" / baseline["sparse_file"])
            != baseline["sparse_sha256"]
        ):
            raise ValueError(f"Frozen encoded partition changed: {partition}")
    return split


def load_development_partition(
    track: str,
    partition: str,
    split: dict,
    preprocessed: Path = PREPROCESSING / "local/run-a",
) -> SparsePartition:
    if partition not in DEVELOPMENT:
        raise ValueError("Phase 05 loaders permit training and validation only")
    if track not in {"A", "D"}:
        raise ValueError("Unknown frozen encoder track")
    members = split["membership"][partition]
    if track == "A":
        directory = FEATURE_ROOT / "local/run-a"
        sparse_path = directory / f"{partition}_sparse.npz"
        aligned_metadata = directory / f"{partition}_metadata.jsonl"
    else:
        directory = FEATURE_ROOT / "local/oov-independent"
        sparse_path = directory / f"{partition}_sparse.npz"
        aligned_metadata = None
    offsets, positions = read_sparse(sparse_path, len(members))
    labels, groups = [], set()
    with (preprocessed / f"{partition}.jsonl").open(encoding="utf-8") as stream:
        for identifier, line in zip(members, stream, strict=True):
            record = json.loads(line)
            meta = record["metadata"]
            if (
                record["status"] != "processed"
                or meta["partition"] != partition
                or meta["sample_id"] != identifier
                or meta["label"] not in (0, 1)
                or not meta["source_group"]
                or meta["source_group"] in groups
            ):
                raise ValueError(f"Inconsistent {partition} metadata")
            labels.append(meta["label"])
            groups.add(meta["source_group"])
    if aligned_metadata is not None:
        with aligned_metadata.open(encoding="utf-8") as stream:
            for identifier, label, line in zip(members, labels, stream, strict=True):
                metadata = json.loads(line)
                if metadata["label"] != label or metadata["sample_id"] != identifier:
                    raise ValueError("Track A sparse metadata differs from approved labels")
    return SparsePartition(
        partition,
        offsets,
        positions,
        np.asarray(members, dtype=np.int64),
        np.asarray(labels, dtype=np.float32),
    )


def balanced_subset(data: SparsePartition, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    by_class = []
    for label in (0, 1):
        candidates = np.flatnonzero(data.labels == label)
        by_class.extend(rng.choice(candidates, per_class, replace=False).tolist())
    return np.sort(by_class)


class BatchLoader:
    """Gather sparse rows lazily and keep ordinal labels paired by construction."""

    def __init__(
        self,
        data: SparsePartition,
        batch_size: int,
        *,
        seed: int,
        shuffle: bool = False,
        rows: np.ndarray | None = None,
    ) -> None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        if shuffle and data.partition != "train":
            raise ValueError("Only training batches may be shuffled")
        self.data, self.batch_size, self.seed, self.shuffle = data, batch_size, seed, shuffle
        self.rows = np.arange(len(data.labels)) if rows is None else np.asarray(rows)
        if (
            self.rows.ndim != 1
            or self.rows.dtype.kind not in "iu"
            or np.any(self.rows < 0)
            or np.any(self.rows >= len(data.labels))
            or len(np.unique(self.rows)) != len(self.rows)
        ):
            raise ValueError("Invalid selected rows")
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")
        self.order = self.rows.copy()
        if self.shuffle:
            np.random.default_rng([self.seed, epoch]).shuffle(self.order)

    def __len__(self) -> int:
        return (len(self.order) + self.batch_size - 1) // self.batch_size

    def batch_rows(self, index: int) -> np.ndarray:
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.batch_size
        return self.order[start : start + self.batch_size]

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        rows = self.batch_rows(index)
        matrices = densify(
            (
                self.data.positions[self.data.offsets[row] : self.data.offsets[row + 1]]
                for row in rows
            ),
            dtype="float32",
        )
        return matrices, self.data.labels[rows, None]

    def as_tensorflow(self):
        import tensorflow as tf

        def generate():
            for i in range(len(self)):
                yield self[i]

        dataset = tf.data.Dataset.from_generator(
            generate,
            output_signature=(
                tf.TensorSpec((None, *SHAPE), tf.float32),
                tf.TensorSpec((None, 1), tf.float32),
            ),
        )
        return dataset.apply(tf.data.experimental.assert_cardinality(len(self)))
