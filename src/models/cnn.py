"""A single channels-last CNN for either approved HTTP feature encoder."""

from tensorflow import keras

from src.models.configuration import CNNConfig


def cnn_layers(config: CNNConfig) -> keras.Model:
    regularizer = keras.regularizers.L2(config.l2) if config.l2 else None
    entry = keras.Input(shape=config.input_shape, dtype="float32", name="binary_http_matrix")
    x = entry
    for number, block in enumerate(config.blocks, 1):
        x = keras.layers.Conv2D(
            block.filters,
            block.kernel_size,
            strides=block.strides,
            padding=block.padding,
            activation=block.activation,
            kernel_regularizer=regularizer,
            name=f"conv_{number}",
        )(x)
        pooling = (
            keras.layers.MaxPooling2D if block.pooling == "max" else keras.layers.AveragePooling2D
        )
        x = pooling(
            pool_size=block.pool_size,
            strides=block.pool_strides,
            padding=block.pool_padding,
            name=f"pool_{number}",
        )(x)
    aggregation = {
        "flatten": keras.layers.Flatten,
        "global_average": keras.layers.GlobalAveragePooling2D,
    }[config.aggregation]
    x = aggregation(name=config.aggregation)(x)
    for number, units in enumerate(config.hidden_units, 1):
        x = keras.layers.Dense(
            units,
            activation=config.hidden_activation,
            kernel_regularizer=regularizer,
            name=f"hidden_{number}",
        )(x)
        if config.dropout:
            x = keras.layers.Dropout(config.dropout, name=f"dropout_{number}")(x)
    prediction = keras.layers.Dense(
        config.output_units,
        activation=config.output_activation,
        name="anomaly_probability",
    )(x)
    return keras.Model(entry, prediction, name="http_request_cnn")
