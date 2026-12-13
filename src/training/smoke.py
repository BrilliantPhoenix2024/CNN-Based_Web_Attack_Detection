"""Bounded smoke training on development-only sparse HTTP feature batches."""

import hashlib
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data.loader import file_sha256
from src.models.configuration import CNNConfig
from src.models.model_factory import build_model, load_model
from src.models.resources import process_memory
from src.training.batch_loader import BatchLoader


def tensor_fingerprint(arrays) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        values = np.asarray(array)
        shape = str(values.shape).encode("ascii")
        digest.update(len(shape).to_bytes(4, "big"))
        digest.update(shape)
        digest.update(values.tobytes())
    return digest.hexdigest()


def train_step(model, matrices, labels, loss_fn, *, observe=None) -> tuple[float, float]:
    with tf.GradientTape() as tape:
        probabilities = model(matrices, training=True)
        loss = tf.reduce_mean(loss_fn(labels, probabilities))
        if model.losses:
            loss += tf.add_n(model.losses)
    tf.debugging.assert_all_finite(loss, "Non-finite training loss")
    if observe is not None:
        observe("forward")
    gradients = tape.gradient(loss, model.trainable_weights)
    if any(gradient is None for gradient in gradients):
        raise ValueError("A trainable parameter has no gradient")
    for gradient in gradients:
        tf.debugging.assert_all_finite(gradient, "Non-finite gradient")
    norm = float(tf.linalg.global_norm(gradients).numpy())
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("No nonzero finite gradient reached the optimizer")
    if observe is not None:
        observe("backward")
    model.optimizer.apply_gradients(zip(gradients, model.trainable_weights, strict=True))
    return float(loss.numpy()), norm


def validation_predictions(model, data: BatchLoader) -> tuple[np.ndarray, np.ndarray]:
    labels, predictions = [], []
    for index in range(len(data)):
        x, y = data[index]
        output = model(tf.convert_to_tensor(x), training=False).numpy()
        if not np.isfinite(output).all() or np.any((output < 0) | (output > 1)):
            raise ValueError("Prediction outside finite probability range")
        predictions.extend(output)
        labels.extend(y)
    return np.asarray(labels), np.asarray(predictions)


def smoke_track(
    config: CNNConfig,
    train: BatchLoader,
    validation: BatchLoader,
    checkpoint: Path,
) -> dict:
    if train.data.partition != "train" or validation.data.partition != "validation":
        raise ValueError("Smoke training requires training and validation batches")
    if len(train.order) > 40 or len(validation.order) > 8:
        raise ValueError("Smoke subset exceeds its hard cap")
    model = build_model(config)
    initial = tensor_fingerprint(model.get_weights())
    loss_fn = tf.keras.losses.get(config.loss)
    timings, losses, norms, batch_sizes = [], [], [], []
    input_buffer_bytes = []
    memory = {"before_training": process_memory()}
    initial_steps = int(model.optimizer.iterations.numpy())
    for index in range(len(train)):
        x, y = train[index]
        inputs, labels = tf.convert_to_tensor(x), tf.convert_to_tensor(y)
        start = time.perf_counter()
        loss, norm = train_step(model, inputs, labels, loss_fn)
        timings.append(time.perf_counter() - start)
        losses.append(loss)
        norms.append(norm)
        batch_sizes.append(len(y))
        input_buffer_bytes.append(x.nbytes)
    steps = int(model.optimizer.iterations.numpy()) - initial_steps
    updated = tensor_fingerprint(model.get_weights())
    if initial == updated or steps != len(train):
        raise ValueError("Smoke run did not update parameters for every batch")
    memory["after_training"] = process_memory()

    start = time.perf_counter()
    labels, probabilities = validation_predictions(model, validation)
    validation_seconds = time.perf_counter() - start
    val_loss = float(tf.reduce_mean(loss_fn(labels, probabilities)).numpy())
    if not np.isfinite(val_loss):
        raise ValueError("Non-finite validation loss")
    model.save(checkpoint)
    restored = load_model(checkpoint)
    _, reloaded = validation_predictions(restored, validation)
    np.testing.assert_allclose(reloaded, probabilities, rtol=0, atol=1e-7)
    if tensor_fingerprint(restored.get_weights()) != updated:
        raise ValueError("Reloaded weights differ from saved parameters")
    if int(restored.optimizer.iterations.numpy()) != initial_steps + steps:
        raise ValueError("Reloaded optimizer iterations differ")
    memory["after_restore"] = process_memory()

    return {
        "smoke_only": True,
        "epochs": 1,
        "training_requests": len(train.order),
        "validation_requests": len(validation.order),
        "training_class_counts": np.bincount(train.data.labels[train.rows].astype(int)).tolist(),
        "validation_class_counts": np.bincount(
            validation.data.labels[validation.rows].astype(int)
        ).tolist(),
        "training_sample_order_sha256": tensor_fingerprint((train.data.sample_ids[train.order],)),
        "validation_sample_order_sha256": tensor_fingerprint(
            (validation.data.sample_ids[validation.order],)
        ),
        "initial_weights_sha256": initial,
        "updated_weights_sha256": updated,
        "optimizer_steps": steps,
        "batch_sizes": batch_sizes,
        "training_step_seconds": timings,
        "training_step_losses": losses,
        "gradient_global_norms": norms,
        "input_buffer_bytes_per_step": input_buffer_bytes,
        "validation_seconds": validation_seconds,
        "validation_loss": val_loss,
        "validation_probability_range": [float(probabilities.min()), float(probabilities.max())],
        "reload_prediction_max_abs_difference": float(np.max(np.abs(reloaded - probabilities))),
        "reload_optimizer_iterations": int(restored.optimizer.iterations.numpy()),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": file_sha256(checkpoint),
        "last_input_device": inputs.device,
        "memory": memory,
    }
