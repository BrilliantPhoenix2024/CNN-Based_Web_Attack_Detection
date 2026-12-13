from dataclasses import asdict, replace

import pytest

from src.models.configuration import cnn_configuration


def test_configuration_roundtrip_fingerprint(small_cnn_config):
    cloned = cnn_configuration(asdict(small_cnn_config))
    assert cloned == small_cnn_config
    assert cloned.fingerprint == small_cnn_config.fingerprint
    assert replace(cloned, learning_rate=0.02).fingerprint != cloned.fingerprint


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("output_units", 2),
        ("input_shape", [170, 200, 1]),
        ("blocks", []),
        ("learning_rate", -1.0),
        ("optimizer", "unknown"),
        ("output_activation", "linear"),
        ("dropout", 1.0),
        ("batch_size", True),
    ],
)
def test_configuration_rejects_unsupported_values(small_cnn_config, field, value):
    values = asdict(small_cnn_config)
    values[field] = value
    with pytest.raises(ValueError):
        cnn_configuration(values)


def test_invalid_spatial_geometry(small_cnn_config):
    values = asdict(small_cnn_config)
    first, second = values["blocks"]
    values["blocks"] = [dict(first, kernel_size=[999, 999], padding="valid"), second]
    with pytest.raises(ValueError, match="collapse"):
        cnn_configuration(values)
