"""TensorFlow CRNN whose labels are the full Latin extended allowlist."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ocr_tensor.charset import recognizer_alphabet

INPUT_H = 32
INPUT_W = 192
WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "models" / "crnn_latin.weights.h5"
ALPHABET_PATH = Path(__file__).resolve().parent.parent / "models" / "crnn_latin_alphabet.txt"

_MODEL = None


def recognize_words(
    crops: list[np.ndarray],
    *,
    weights: Path | None = None,
    batch_size: int = 32,
) -> list[tuple[str, float]]:
    if not crops:
        return []
    model, alphabet = _get_model(weights)
    batch = np.stack([fit_image(crop) for crop in crops]).astype("float32")
    logits = model.predict(batch, batch_size=batch_size, verbose=0)
    return _decode(logits, alphabet)


def fit_image(image: np.ndarray) -> np.ndarray:
    """Top-left letterbox to the training size. White is 1, ink is 0."""
    gray = _gray(image)
    x_scale = INPUT_W / max(1, gray.shape[1])
    y_scale = INPUT_H / max(1, gray.shape[0])
    if x_scale <= y_scale:
        resize_w = INPUT_W
        resize_h = max(1, int(round((INPUT_W / gray.shape[1]) * gray.shape[0])))
    else:
        resize_h = INPUT_H
        resize_w = max(1, int(round((INPUT_H / gray.shape[0]) * gray.shape[1])))
    resized = cv2.resize(gray, (resize_w, resize_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((INPUT_H, INPUT_W), 255, dtype=np.uint8)
    canvas[: min(INPUT_H, resized.shape[0]), : min(INPUT_W, resized.shape[1])] = resized[:INPUT_H, :INPUT_W]
    return (canvas.astype("float32") / 255.0)[..., np.newaxis]


def build_model(n_classes: int):
    from tensorflow import keras

    inputs = keras.Input((INPUT_H, INPUT_W, 1))
    x = keras.layers.Conv2D(64, 3, padding="same", activation="relu")(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPool2D((2, 2))(x)
    x = keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPool2D((2, 2))(x)
    x = keras.layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPool2D((2, 1))(x)
    x = keras.layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = keras.layers.Permute((2, 1, 3))(x)
    x = keras.layers.Reshape((INPUT_W // 4, (INPUT_H // 8) * 256))(x)
    x = keras.layers.Bidirectional(keras.layers.LSTM(192, return_sequences=True))(x)
    x = keras.layers.Bidirectional(keras.layers.LSTM(192, return_sequences=True))(x)
    x = keras.layers.Dense(n_classes)(x)
    return keras.Model(inputs, x)


def _get_model(weights: Path | None):
    global _MODEL
    path = weights or WEIGHTS_PATH
    key = str(path)
    if _MODEL is not None and _MODEL[0] == key:
        return _MODEL[1], _MODEL[2]
    if not path.exists():
        raise RuntimeError(
            f"Latin CRNN weights not found at {path}. Train them with: "
            "python -m ocr_tensor.train_latin"
        )
    alphabet = _read_alphabet(path)
    model = build_model(len(alphabet) + 1)
    model.load_weights(str(path))
    _MODEL = (key, model, alphabet)
    return model, alphabet


def _read_alphabet(weights: Path) -> str:
    sidecar = weights.with_name(weights.stem + "_alphabet.txt")
    if sidecar.exists():
        return sidecar.read_text(encoding="utf-8")
    if ALPHABET_PATH.exists() and weights == WEIGHTS_PATH:
        return ALPHABET_PATH.read_text(encoding="utf-8")
    return recognizer_alphabet()


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _decode(logits: np.ndarray, alphabet: str) -> list[tuple[str, float]]:
    labels = logits.argmax(axis=-1)
    peaks = logits.max(axis=-1)
    # logits are unnormalized; confidence uses a softmax peak
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    conf_map = probs.max(axis=-1)
    decoded: list[tuple[str, float]] = []
    for seq, seq_conf in zip(labels, conf_map):
        chars: list[str] = []
        used: list[float] = []
        prev = -1
        for index, score in zip(seq.tolist(), seq_conf.tolist()):
            if index == prev:
                continue
            prev = index
            if index <= 0 or index > len(alphabet):
                continue
            chars.append(alphabet[index - 1])
            used.append(float(score))
        conf = sum(used) / len(used) if used else 0.0
        from ocr_tensor.repair import repair_word

        decoded.append((repair_word("".join(chars)), conf))
    del peaks
    return decoded
