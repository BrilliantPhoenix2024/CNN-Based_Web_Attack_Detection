import numpy as np
import pytest

from src.features.matrix_encoder import densify
from src.training.batch_loader import BatchLoader, SparsePartition, load_development_partition


def fixture(partition):
    return SparsePartition(
        partition,
        np.array([0, 1, 3, 4], dtype=np.uint32),
        np.array([0, 170, 33999, 42], dtype=np.uint16),
        np.array([10, 11, 12]),
        np.array([0, 1, 0], dtype=np.float32),
    )


def test_ordered_batch_alignment_and_remainder():
    data = fixture("validation")
    loader = BatchLoader(data, 2, seed=42)
    x, y = loader[0]
    assert x.dtype == np.float32
    assert np.array_equal(x, densify([(0,), (170, 33999)], dtype="float32"))
    assert y[:, 0].tolist() == [0, 1]
    assert len(loader) == 2 and loader[1][0].shape == (1, 200, 170, 1)
    assert loader[1][1].tolist() == [[0]]


def test_shuffling_is_deterministic_and_labels_follow_rows():
    train = fixture("train")
    left = BatchLoader(train, 2, seed=42, shuffle=True)
    right = BatchLoader(train, 2, seed=42, shuffle=True)
    for epoch in (0, 1, 19):
        left.set_epoch(epoch)
        right.set_epoch(epoch)
        for i in range(len(left)):
            assert np.array_equal(left.batch_rows(i), right.batch_rows(i))
            assert np.array_equal(left[i][1], train.labels[left.batch_rows(i), None])


def test_test_is_rejected_before_path_access_and_validation_cannot_shuffle():
    with pytest.raises(ValueError, match="training and validation only"):
        load_development_partition("A", "test", {}, None)
    with pytest.raises(ValueError, match="Only training"):
        BatchLoader(fixture("validation"), 2, seed=42, shuffle=True)


def test_tensorflow_dataset_matches_numpy_batches():
    loader = BatchLoader(fixture("validation"), 2, seed=42)
    for (x, y), i in zip(loader.as_tensorflow().as_numpy_iterator(), range(2), strict=True):
        assert np.array_equal(x, loader[i][0])
        assert np.array_equal(y, loader[i][1])
