"""TensorFlow CRNN character recognizer.

The network matches the public keras-ocr CRNN (CNN, spatial transformer, bidirectional
LSTM, CTC) so the released ``crnn_kurapan`` weights load. That checkpoint reads
digits and lowercase English letters. A later checkpoint can be passed with
``--crnn-weights`` when it was trained on the same head.
"""

from __future__ import annotations

import hashlib
import string
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ALPHABET = string.digits + string.ascii_lowercase
WEIGHTS_URL = "https://github.com/faustomorales/keras-ocr/releases/download/v0.8.4/crnn_kurapan.h5"
WEIGHTS_SHA256 = "a7d8086ac8f5c3d6a0a828f7d6fbabcaf815415dd125c32533013f85603be46d"
INPUT_H = 31
INPUT_W = 200

_MODEL = None


def recognize_words(crops: list[np.ndarray], *, weights: Path | None = None, batch_size: int = 32) -> list[tuple[str, float]]:
    """Read words with the Latin-extended CRNN (capitals, accents, Turkish, punctuation)."""
    from ocr_tensor.latin_crnn import recognize_words as recognize_latin

    return recognize_latin(crops, weights=weights, batch_size=batch_size)


def _get_model(weights: Path | None):
    global _MODEL
    key = str(weights) if weights else "kurapan"
    if _MODEL is not None and _MODEL[0] == key:
        return _MODEL[1], _MODEL[2]
    path = weights if weights is not None else _download_default()
    model = _build()
    model.load_weights(str(path))
    _MODEL = (key, model, ALPHABET)
    return model, ALPHABET


def _download_default() -> Path:
    dest = Path(__file__).resolve().parent.parent / "models" / "crnn_kurapan.h5"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and _sha256(dest) == WEIGHTS_SHA256:
        return dest
    print(f"Downloading TensorFlow CRNN weights to {dest}", flush=True)
    urllib.request.urlretrieve(WEIGHTS_URL, dest)
    digest = _sha256(dest)
    if digest != WEIGHTS_SHA256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"CRNN weight checksum mismatch: {digest}")
    return dest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare(image: np.ndarray) -> np.ndarray:
    """Match the keras-ocr CRNN input: top-left letterbox, then grayscale."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    fitted = _letterbox(image, INPUT_W, INPUT_H, cval=0)
    gray = cv2.cvtColor(fitted, cv2.COLOR_RGB2GRAY)
    return (gray.astype("float32") / 255.0)[..., np.newaxis]


def _letterbox(image: np.ndarray, width: int, height: int, cval: int) -> np.ndarray:
    """Top-left letterbox used by the public CRNN training pipeline."""
    x_scale = width / image.shape[1]
    y_scale = height / image.shape[0]
    if x_scale <= y_scale:
        resize_width = width
        resize_height = int((width / image.shape[1]) * image.shape[0])
    else:
        resize_height = height
        resize_width = int((height / image.shape[0]) * image.shape[1])
    resize_width = max(1, resize_width)
    resize_height = max(1, resize_height)
    resized = cv2.resize(image, (resize_width, resize_height))
    canvas = np.full((height, width, 3), cval, dtype=np.uint8)
    canvas[: min(height, resized.shape[0]), : min(width, resized.shape[1])] = resized[:height, :width]
    return canvas


def _decode(probs: np.ndarray, alphabet: str) -> list[tuple[str, float]]:
    blank = len(alphabet)
    labels = probs.argmax(axis=-1)
    scores = probs.max(axis=-1)
    decoded: list[tuple[str, float]] = []
    for seq, seq_scores in zip(labels, scores):
        chars: list[str] = []
        used: list[float] = []
        prev = -1
        for index, score in zip(seq.tolist(), seq_scores.tolist()):
            if index == prev:
                continue
            prev = index
            if index == blank or index < 0 or index >= len(alphabet):
                continue
            chars.append(alphabet[index])
            used.append(float(score))
        conf = sum(used) / len(used) if used else 0.0
        decoded.append(("".join(chars), conf))
    return decoded


def _build():
    import tensorflow as tf
    from tensorflow import keras

    filters = (64, 128, 256, 256, 512, 512, 512)
    rnn_units = (128, 128)
    pool_size = 2
    height, width = INPUT_H, INPUT_W
    inputs = keras.layers.Input((height, width, 1))
    x = keras.layers.Permute((2, 1, 3))(inputs)
    x = keras.layers.Lambda(lambda t: t[:, :, ::-1])(x)
    x = keras.layers.Conv2D(filters[0], (3, 3), activation="relu", padding="same", name="conv_1")(x)
    x = keras.layers.Conv2D(filters[1], (3, 3), activation="relu", padding="same", name="conv_2")(x)
    x = keras.layers.Conv2D(filters[2], (3, 3), activation="relu", padding="same", name="conv_3")(x)
    x = keras.layers.BatchNormalization(name="bn_3")(x)
    x = keras.layers.MaxPooling2D(pool_size=(pool_size, pool_size), name="maxpool_3")(x)
    x = keras.layers.Conv2D(filters[3], (3, 3), activation="relu", padding="same", name="conv_4")(x)
    x = keras.layers.Conv2D(filters[4], (3, 3), activation="relu", padding="same", name="conv_5")(x)
    x = keras.layers.BatchNormalization(name="bn_5")(x)
    x = keras.layers.MaxPooling2D(pool_size=(pool_size, pool_size), name="maxpool_5")(x)
    x = keras.layers.Conv2D(filters[5], (3, 3), activation="relu", padding="same", name="conv_6")(x)
    x = keras.layers.Conv2D(filters[6], (3, 3), activation="relu", padding="same", name="conv_7")(x)
    x = keras.layers.BatchNormalization(name="bn_7")(x)

    stn_shape = (width // pool_size**2, height // pool_size**2, filters[6])
    stn_in = keras.layers.Input(shape=stn_shape)
    loc = keras.layers.Conv2D(16, (5, 5), padding="same", activation="relu")(stn_in)
    loc = keras.layers.Conv2D(32, (5, 5), padding="same", activation="relu")(loc)
    loc = keras.layers.Flatten()(loc)
    loc = keras.layers.Dense(64, activation="relu")(loc)
    loc = keras.layers.Dense(6)(loc)
    localization = keras.models.Model(inputs=stn_in, outputs=loc)
    x = keras.layers.Lambda(_transform, output_shape=stn_shape)([x, localization(x)])
    x = keras.layers.Reshape(
        target_shape=(width // pool_size**2, (height // pool_size**2) * filters[-1]),
        name="reshape",
    )(x)
    x = keras.layers.Dense(rnn_units[0], activation="relu", name="fc_9")(x)
    forward = keras.layers.LSTM(rnn_units[0], kernel_initializer="he_normal", return_sequences=True, name="lstm_10")(x)
    backward = keras.layers.LSTM(
        rnn_units[0],
        kernel_initializer="he_normal",
        go_backwards=True,
        return_sequences=True,
        name="lstm_10_back",
    )(x)
    added = keras.layers.Add()([forward, backward])
    forward = keras.layers.LSTM(rnn_units[1], kernel_initializer="he_normal", return_sequences=True, name="lstm_11")(added)
    backward = keras.layers.LSTM(
        rnn_units[1],
        kernel_initializer="he_normal",
        go_backwards=True,
        return_sequences=True,
        name="lstm_11_back",
    )(added)
    x = keras.layers.Concatenate()([forward, backward])
    x = keras.layers.Dropout(0.25, name="dropout")(x)
    x = keras.layers.Dense(len(ALPHABET) + 1, kernel_initializer="he_normal", activation="softmax", name="fc_12")(x)
    x = keras.layers.Lambda(lambda t: t[:, 2:])(x)
    del tf
    return keras.models.Model(inputs=inputs, outputs=x)


def _repeat(x, num_repeats):
    import tensorflow as tf

    ones = tf.ones((1, num_repeats), dtype="int32")
    x = tf.reshape(x, shape=(-1, 1))
    x = tf.matmul(x, ones)
    return tf.reshape(x, [-1])


def _meshgrid(height, width):
    import tensorflow as tf

    x_linspace = tf.linspace(-1.0, 1.0, width)
    y_linspace = tf.linspace(-1.0, 1.0, height)
    x_coordinates, y_coordinates = tf.meshgrid(x_linspace, y_linspace)
    x_coordinates = tf.reshape(x_coordinates, shape=(1, -1))
    y_coordinates = tf.reshape(y_coordinates, shape=(1, -1))
    ones = tf.ones_like(x_coordinates)
    return tf.concat([x_coordinates, y_coordinates, ones], 0)


def _transform(inputs):
    """Spatial transformer used by the keras-ocr CRNN checkpoint."""
    import tensorflow as tf

    locnet_x, locnet_y = inputs
    output_size = locnet_x.shape[1:]
    batch_size = tf.shape(locnet_x)[0]
    height = tf.shape(locnet_x)[1]
    width = tf.shape(locnet_x)[2]
    num_channels = tf.shape(locnet_x)[3]
    locnet_y = tf.reshape(tf.cast(locnet_y, "float32"), (-1, 2, 3))

    output_height = output_size[0]
    output_width = output_size[1]
    indices_grid = _meshgrid(output_height, output_width)
    indices_grid = tf.reshape(tf.tile(tf.reshape(tf.expand_dims(indices_grid, 0), [-1]), tf.stack([batch_size])), tf.stack([batch_size, 3, -1]))
    transformed_grid = tf.matmul(locnet_y, indices_grid)
    x = tf.reshape(tf.slice(transformed_grid, [0, 0, 0], [-1, 1, -1]), [-1])
    y = tf.reshape(tf.slice(transformed_grid, [0, 1, 0], [-1, 1, -1]), [-1])

    height_f = tf.cast(height, "float32")
    width_f = tf.cast(width, "float32")
    x = 0.5 * (tf.cast(x, "float32") + 1.0) * width_f
    y = 0.5 * (tf.cast(y, "float32") + 1.0) * height_f
    x0 = tf.cast(tf.floor(x), "int32")
    x1 = x0 + 1
    y0 = tf.cast(tf.floor(y), "int32")
    y1 = y0 + 1
    max_y = tf.cast(height - 1, "int32")
    max_x = tf.cast(width - 1, "int32")
    zero = tf.zeros([], dtype="int32")
    x0 = tf.clip_by_value(x0, zero, max_x)
    x1 = tf.clip_by_value(x1, zero, max_x)
    y0 = tf.clip_by_value(y0, zero, max_y)
    y1 = tf.clip_by_value(y1, zero, max_y)

    flat = width * height
    base = _repeat(tf.range(batch_size) * flat, output_height * output_width)
    flat_image = tf.cast(tf.reshape(locnet_x, (-1, num_channels)), "float32")
    idx_a = base + y0 * width + x0
    idx_b = base + y1 * width + x0
    idx_c = base + y0 * width + x1
    idx_d = base + y1 * width + x1
    x0f, x1f = tf.cast(x0, "float32"), tf.cast(x1, "float32")
    y0f, y1f = tf.cast(y0, "float32"), tf.cast(y1, "float32")
    area_a = tf.expand_dims((x1f - x) * (y1f - y), 1)
    area_b = tf.expand_dims((x1f - x) * (y - y0f), 1)
    area_c = tf.expand_dims((x - x0f) * (y1f - y), 1)
    area_d = tf.expand_dims((x - x0f) * (y - y0f), 1)
    transformed = area_a * tf.gather(flat_image, idx_a) + area_b * tf.gather(flat_image, idx_b)
    transformed = transformed + area_c * tf.gather(flat_image, idx_c) + area_d * tf.gather(flat_image, idx_d)
    return tf.reshape(transformed, (batch_size, output_height, output_width, num_channels))
