import numpy as np

from src.features.matrix_encoder import MatrixEncoder
from src.features.oov_encoder import OOVEncoder, Strategy
from src.features.vocabulary import fit_training
from src.training.batch_loader import BatchLoader, SparsePartition
from src.training.smoke import smoke_track


def from_encoder(encoder, partition):
    offsets, positions = [0], []
    for tokens in (("x", "y"), ("z", "w")):
        positions.extend(encoder.indices(tokens))
        offsets.append(len(positions))
    return SparsePartition(
        partition,
        np.asarray(offsets, dtype=np.uint32),
        np.asarray(positions, dtype=np.uint16),
        np.asarray([11, 12]),
        np.asarray([0, 1], dtype=np.float32),
    )


def test_each_feature_track_backpropagates_and_reloads(tmp_path, small_cnn_config):
    vocabulary, _, _ = fit_training(
        [("x", "y"), ("z", "w")], max_known_tokens=4, min_term_frequency=1
    )
    encoders = {
        "A": MatrixEncoder(vocabulary),
        "D": OOVEncoder(Strategy("full_hash", 34000, 0, 3), 42, None),
    }
    output = {}
    for track, encoder in encoders.items():
        training = BatchLoader(from_encoder(encoder, "train"), 2, seed=42, shuffle=True)
        validation = BatchLoader(from_encoder(encoder, "validation"), 2, seed=42)
        result = smoke_track(small_cnn_config, training, validation, tmp_path / f"{track}.keras")
        assert result["optimizer_steps"] == result["reload_optimizer_iterations"] == 1
        assert result["initial_weights_sha256"] != result["updated_weights_sha256"]
        assert result["gradient_global_norms"][0] > 0
        assert result["reload_prediction_max_abs_difference"] <= 1e-7
        output[track] = result
    assert output["A"]["initial_weights_sha256"] == output["D"]["initial_weights_sha256"]
    assert (
        output["A"]["training_sample_order_sha256"] == output["D"]["training_sample_order_sha256"]
    )
