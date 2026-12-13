"""Check the actual TensorFlow device and software before training."""

import math
import platform
import sys
from importlib.metadata import version

PINS = {"tensorflow": "2.19.1", "keras": "3.10.0", "numpy": "2.1.3", "PyYAML": "6.0.2"}


def verify_environment(*, require_gpu: bool) -> dict:
    versions = {name: version(name) for name in PINS}
    if versions != PINS or not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise RuntimeError(f"Unsupported environment: {sys.version.split()[0]}, {versions}")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    physical = tf.config.list_physical_devices("GPU")
    probe = None
    if require_gpu:
        if not physical or not tf.test.is_built_with_cuda():
            raise RuntimeError("TensorFlow cannot see a CUDA GPU. Enable a GPU accelerator.")
        for device in physical:
            tf.config.experimental.set_memory_growth(device, True)
        soft = tf.config.get_soft_device_placement()
        tf.config.set_soft_device_placement(False)
        try:
            with tf.device("/GPU:0"):
                kernel = tf.constant(1.0, shape=(3, 3, 1, 2))
                with tf.GradientTape() as tape:
                    tape.watch(kernel)
                    image = tf.ones((1, 8, 8, 1))
                    output = tf.nn.conv2d(image, kernel, strides=1, padding="VALID")
                    loss = tf.reduce_sum(output)
                gradient = tape.gradient(loss, kernel)
                if gradient is None or any(
                    "/device:GPU:" not in tensor.device for tensor in (output, gradient)
                ):
                    raise RuntimeError("Convolution or its gradient fell back from GPU")
                sums = [float(tf.reduce_sum(tensor).numpy()) for tensor in (output, gradient)]
                if not all(math.isfinite(value) and value > 0 for value in sums):
                    raise RuntimeError("GPU convolution probe produced invalid values")
                probe = {"forward": output.device, "backward": gradient.device, "sums": sums}
        finally:
            tf.config.set_soft_device_placement(soft)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": versions,
        "tensorflow_build": tf.sysconfig.get_build_info(),
        "gpus": [tf.config.experimental.get_device_details(device) for device in physical],
        "gpu_probe": probe,
    }
