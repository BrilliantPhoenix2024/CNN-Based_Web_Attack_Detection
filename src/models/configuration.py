"""Versioned, validated CNN configuration and canonical model fingerprints."""

import hashlib
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

from src.data.splitter import canonical_json
from src.features.vocabulary import SHAPE

ACTIVATIONS = {"relu", "elu", "tanh", "sigmoid", "linear"}
PADDING = {"same", "valid"}


def positive_integer(value: int) -> bool:
    return type(value) is int and value > 0


def pair(value: tuple[int, int]) -> bool:
    return len(value) == 2 and all(positive_integer(n) for n in value)


def numeric(value: float) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True)
class ConvBlock:
    filters: int
    kernel_size: tuple[int, int]
    strides: tuple[int, int]
    padding: str
    activation: str
    pooling: str
    pool_size: tuple[int, int]
    pool_strides: tuple[int, int]
    pool_padding: str

    def __post_init__(self) -> None:
        if not positive_integer(self.filters) or not all(
            pair(value)
            for value in (self.kernel_size, self.strides, self.pool_size, self.pool_strides)
        ):
            raise ValueError("Invalid convolution or pooling dimensions")
        if (
            self.activation not in ACTIVATIONS
            or self.padding not in PADDING
            or self.pool_padding not in PADDING
            or self.pooling not in {"max", "average"}
        ):
            raise ValueError("Unsupported block activation, padding, or pooling")


def spatial_output(size: int, kernel: int, stride: int, padding: str) -> int:
    result = (size + stride - 1) // stride if padding == "same" else (size - kernel) // stride + 1
    if result < 1:
        raise ValueError("CNN blocks collapse a spatial dimension")
    return result


@dataclass(frozen=True)
class CNNConfig:
    version: int
    input_shape: tuple[int, int, int]
    blocks: tuple[ConvBlock, ...]
    aggregation: str
    hidden_units: tuple[int, ...]
    hidden_activation: str
    output_units: int
    output_activation: str
    loss: str
    optimizer: str
    learning_rate: float
    seed: int
    batch_size: int
    threshold: float
    l2: float
    dropout: float

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != 1 or self.input_shape != SHAPE:
            raise ValueError("Unsupported CNN version or input shape")
        if (
            not self.blocks
            or not self.hidden_units
            or not all(positive_integer(units) for units in self.hidden_units)
        ):
            raise ValueError("At least one convolution block and one valid hidden layer required")
        if (
            self.aggregation not in {"flatten", "global_average"}
            or self.hidden_activation not in ACTIVATIONS
            or type(self.output_units) is not int
            or self.output_units != 1
            or self.output_activation != "sigmoid"
            or self.loss not in {"binary_crossentropy", "binary_focal_crossentropy"}
            or self.optimizer not in {"sgd", "adam"}
        ):
            raise ValueError("Unsupported architecture or binary compile settings")
        if (
            not all(numeric(v) for v in (self.learning_rate, self.threshold, self.l2, self.dropout))
            or not self.learning_rate > 0
            or not 0 < self.threshold < 1
            or not 0 <= self.dropout < 1
            or self.l2 < 0
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**31
            or not positive_integer(self.batch_size)
        ):
            raise ValueError(
                "Invalid learning rate, threshold, regularization, seed, or batch size"
            )
        height, width, _ = self.input_shape
        for block in self.blocks:
            height = spatial_output(height, block.kernel_size[0], block.strides[0], block.padding)
            width = spatial_output(width, block.kernel_size[1], block.strides[1], block.padding)
            height = spatial_output(
                height, block.pool_size[0], block.pool_strides[0], block.pool_padding
            )
            width = spatial_output(
                width, block.pool_size[1], block.pool_strides[1], block.pool_padding
            )

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(canonical_json(asdict(self))).hexdigest()


def checked_mapping(value: dict, model: type) -> dict:
    if not isinstance(value, dict) or set(value) != {field.name for field in fields(model)}:
        raise ValueError(f"Unknown or missing configuration keys for {model.__name__}")
    return dict(value)


def cnn_configuration(value: dict) -> CNNConfig:
    config = checked_mapping(value, CNNConfig)
    try:
        blocks = []
        for raw in config["blocks"]:
            block = checked_mapping(raw, ConvBlock)
            for name in ("kernel_size", "strides", "pool_size", "pool_strides"):
                block[name] = tuple(block[name])
            blocks.append(ConvBlock(**block))
        config["blocks"] = tuple(blocks)
        config["input_shape"] = tuple(config["input_shape"])
        config["hidden_units"] = tuple(config["hidden_units"])
        return CNNConfig(**config)
    except TypeError as exc:
        raise ValueError("Invalid CNN configuration types") from exc


def load_cnn_configuration(path: Path) -> CNNConfig:
    return cnn_configuration(yaml.safe_load(path.read_text(encoding="utf-8")))
