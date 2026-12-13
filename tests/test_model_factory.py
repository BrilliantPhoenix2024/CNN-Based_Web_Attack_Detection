import numpy as np
from tensorflow import keras

from src.models.model_factory import build_model
from src.training.smoke import tensor_fingerprint


def test_seeded_factory_compile_and_loss(small_cnn_config):
    a = build_model(small_cnn_config)
    d = build_model(small_cnn_config)
    assert tensor_fingerprint(a.get_weights()) == tensor_fingerprint(d.get_weights())
    assert isinstance(a.optimizer, keras.optimizers.SGD)
    assert np.isclose(float(a.optimizer.learning_rate.numpy()), 0.01)
    assert a.loss is keras.losses.binary_crossentropy
    raw = build_model(small_cnn_config, compile_model=False)
    assert getattr(raw, "optimizer", None) is None
