from dataclasses import replace
from pathlib import Path

import pytest

from src.models.configuration import load_cnn_configuration


@pytest.fixture
def small_cnn_config():
    config = load_cnn_configuration(Path(__file__).resolve().parents[1] / "configs/cnn.yaml")
    return replace(
        config,
        blocks=tuple(replace(block, filters=2) for block in config.blocks),
        aggregation="global_average",
        hidden_units=(4,),
        batch_size=2,
    )
