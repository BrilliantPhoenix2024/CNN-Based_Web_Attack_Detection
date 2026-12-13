"""Build and load reproducible TensorFlow/Keras classifiers."""

from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from src.features.vocabulary import SHAPE
from src.models.cnn import cnn_layers
from src.models.configuration import CNNConfig


def build_model(config: CNNConfig, *, compile_model: bool = True) -> keras.Model:
    keras.utils.set_random_seed(config.seed)
    tf.config.experimental.enable_op_determinism()
    model = cnn_layers(config)
    if compile_model:
        optimizer_type = {"sgd": keras.optimizers.SGD, "adam": keras.optimizers.Adam}[
            config.optimizer
        ]
        model.compile(
            optimizer=optimizer_type(learning_rate=config.learning_rate),
            loss=keras.losses.get(config.loss),
            metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=config.threshold)],
        )
    return model


def load_model(path: Path, *, compile_model: bool = True) -> keras.Model:
    if path.suffix != ".keras":
        raise ValueError("Only native .keras checkpoints are supported")
    model = keras.models.load_model(path, compile=compile_model, safe_mode=True)
    if model.input_shape[1:] != SHAPE or model.output_shape[1:] != (1,):
        raise ValueError("Checkpoint does not match the binary HTTP input/output contract")
    return model
