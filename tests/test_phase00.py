from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "reproduction.yaml"


@pytest.fixture(scope="module")
def protocol():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_dataset_identity_and_labels(protocol):
    assert protocol["dataset"] == {
        "name": "CSIC2010v2",
        "labels": {"normal": 0, "malicious": 1},
    }


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("controlled", {"train": 0.6, "validation": 0.1, "test": 0.3}),
        ("paper_reference", {"train": 0.7, "holdout": 0.3}),
    ],
)
def test_split_protocol(protocol, name, expected):
    assert protocol["split"]["seed"] == 42
    assert protocol["split"][name] == expected
    assert sum(expected.values()) == pytest.approx(1.0)


def test_paper_aligned_training_contract(protocol):
    assert protocol["representation"]["input_shape"] == [200, 170, 1]
    assert protocol["training"] == {
        "epoch_budgets": [200, 400],
        "optimizer": "sgd",
        "loss": "binary_crossentropy",
    }
