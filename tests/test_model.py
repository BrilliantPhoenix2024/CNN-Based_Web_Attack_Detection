import numpy as np

from src.models.model_factory import build_model


def test_binary_matrix_forward_pass(small_cnn_config):
    model = build_model(small_cnn_config)
    matrices = np.zeros((2, 200, 170, 1), dtype=np.float32)
    matrices[0, 0, 1, 0] = 1
    probabilities = model(matrices, training=False).numpy()
    assert model.input_shape == (None, 200, 170, 1)
    assert model.output_shape == (None, 1)
    assert probabilities.shape == (2, 1)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_primary_shapes_and_parameter_count():
    from pathlib import Path

    from src.models.configuration import load_cnn_configuration

    config = load_cnn_configuration(Path(__file__).resolve().parents[1] / "configs/cnn.yaml")
    model = build_model(config, compile_model=False)
    assert model.get_layer("conv_1").output.shape[1:] == (200, 170, 32)
    assert model.get_layer("pool_2").output.shape[1:] == (50, 42, 64)
    assert model.get_layer("flatten").output.shape[1:] == (134400,)
    assert model.count_params() == 8620545
