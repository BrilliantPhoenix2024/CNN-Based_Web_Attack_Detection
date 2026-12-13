import numpy as np
import pytest

from src.models.model_factory import build_model, load_model


def test_native_model_roundtrip(tmp_path, small_cnn_config):
    model = build_model(small_cnn_config)
    inputs = np.zeros((1, 200, 170, 1), dtype=np.float32)
    inputs[0, 20, 15, 0] = 1
    prediction = model(inputs).numpy()
    path = tmp_path / "model.keras"
    model.save(path)
    restored = load_model(path, compile_model=False)
    np.testing.assert_allclose(restored(inputs).numpy(), prediction, atol=1e-7, rtol=0)
    with pytest.raises(ValueError, match="native"):
        load_model(tmp_path / "invalid.h5")
