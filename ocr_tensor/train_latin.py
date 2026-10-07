"""Train the Latin CRNN on synthetic glyphs from the charset allowlist."""

from __future__ import annotations

import random

import numpy as np

from ocr_tensor.charset import recognizer_alphabet
from ocr_tensor.latin_crnn import ALPHABET_PATH, INPUT_H, INPUT_W, WEIGHTS_PATH, build_model, fit_image
from ocr_tensor.synth import covered_characters, random_text, render_word

PROBES = (
    "Hello",
    "Mary",
    "D\u00e9sir\u00e9",
    "V\u00e1clav",
    "J\u00fcrgen",
    "Ni\u00f1o",
    "Esbj\u00f6rn",
    "fa\u00e7ade",
    "\u00e7\u011f\u0131\u00f6\u015f\u00fc",
    "\u0130stanbul",
    "\u0131s\u0131",
    "\u0141\u00f3d\u017a",
    "na\u00efve",
    "K\u00f8benhavn",
    "S\u00e3o",
)


def train(steps: int = 4000, batch_size: int = 32, seed: int = 7, resume: bool = False, lr: float = 1e-3):
    import tensorflow as tf

    alphabet = recognizer_alphabet()
    covered = covered_characters(alphabet)
    missing = [ch for ch in alphabet if ch not in covered]
    print(f"Alphabet {len(alphabet)}  renderable {len(covered)}  missing {len(missing)}", flush=True)
    if missing:
        print("No font glyph for:", "".join(missing), flush=True)

    model = build_model(len(alphabet) + 1)
    if resume:
        if not WEIGHTS_PATH.exists():
            raise RuntimeError(f"No weights to resume from at {WEIGHTS_PATH}")
        model.load_weights(str(WEIGHTS_PATH))
        print(f"resumed {WEIGHTS_PATH}", flush=True)
    opt = tf.keras.optimizers.Adam(lr, clipnorm=5.0)
    index = {ch: i + 1 for i, ch in enumerate(alphabet)}
    rng = random.Random(seed)
    max_label = 20

    @tf.function
    def train_step(images, labels, label_length):
        with tf.GradientTape() as tape:
            logits = model(images, training=True)
            time_steps = tf.shape(logits)[1]
            logit_length = tf.fill([tf.shape(logits)[0]], time_steps)
            losses = tf.nn.ctc_loss(
                labels=labels,
                logits=logits,
                label_length=label_length,
                logit_length=logit_length,
                logits_time_major=False,
                blank_index=0,
            )
            loss = tf.reduce_mean(losses)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    best_score = 0.933 if resume else -1.0
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        images, labels, lengths = _batch(rng, alphabet, covered, index, batch_size, max_label)
        loss = float(train_step(images, labels, lengths))
        if step % 50 == 0 or step == 1:
            print(f"step {step}/{steps}  loss {loss:.3f}", flush=True)
        if step == 2000:
            opt.learning_rate.assign(1e-4)
            print("learning rate 1e-4", flush=True)
        if step % 400 == 0 or step == steps:
            score, report = _probe(model, alphabet)
            safe = report.encode("ascii", "backslashreplace").decode("ascii")
            print(f"probe {score:.3f}  {safe}", flush=True)
            if score > best_score:
                best_score = score
                model.save_weights(str(WEIGHTS_PATH))
                ALPHABET_PATH.write_text(alphabet, encoding="utf-8")
                print(f"saved {WEIGHTS_PATH}", flush=True)
            if step == steps:
                covered_hits, missed = _single_char_coverage(model, alphabet, covered)
                print(
                    f"single-char {covered_hits}/{len(covered)}  missed {missed}",
                    flush=True,
                )
    return WEIGHTS_PATH


def _focus_text(rng: random.Random, alphabet: str, covered: set[str]) -> str:
    """Oversample lookalikes: dotless ?, dotted i, capital I, l, and 1."""
    focus = [ch for ch in "iIl1\u0131\u0130\u00e7\u015f\u011f\u00f6\u00fc\u00f8\u0142\u00ef\u00e9\u00f1" if ch in covered]
    rare = [ch for ch in alphabet if ch in covered and ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"]
    pool = focus + rare[:40]
    body = [rng.choice(pool) for _ in range(rng.randint(2, 8))]
    if rng.random() < 0.5 and "a" in covered:
        body = [rng.choice("aeiou") if ch in "iIl1" and rng.random() < 0.3 else ch for ch in body]
    return "".join(body)


def _batch(rng, alphabet, covered, index, batch_size, max_label):
    images = np.zeros((batch_size, INPUT_H, INPUT_W, 1), dtype="float32")
    labels = np.zeros((batch_size, max_label), dtype="int32")
    lengths = np.zeros((batch_size,), dtype="int32")
    for i in range(batch_size):
        if rng.random() < 0.4:
            text = _focus_text(rng, alphabet, covered)
        else:
            text = random_text(rng, alphabet, covered)[:max_label]
        text = "".join(ch for ch in text if ch in index)
        if not text:
            text = "a"
        gray = render_word(text, rng, degrade=True)
        images[i] = fit_image(gray)
        encoded = [index[ch] for ch in text]
        labels[i, : len(encoded)] = encoded
        lengths[i] = len(encoded)
    return images, labels, lengths


def _probe(model, alphabet: str) -> tuple[float, str]:
    from ocr_tensor.latin_crnn import _decode

    rng = random.Random(0)
    images = [fit_image(render_word(text, rng, degrade=False)) for text in PROBES]
    logits = model.predict(np.stack(images), verbose=0)
    pairs = _decode(logits, alphabet)
    hits = sum(got == text for text, (got, _) in zip(PROBES, pairs))
    shown = " | ".join(f"{text}->{got}" for text, (got, _) in zip(PROBES, pairs))
    return hits / len(PROBES), shown


def _single_char_coverage(model, alphabet: str, covered: set[str]) -> tuple[int, str]:
    from ocr_tensor.latin_crnn import _decode

    rng = random.Random(1)
    chars = [ch for ch in alphabet if ch in covered]
    images = np.stack([fit_image(render_word(ch, rng, degrade=False)) for ch in chars])
    pairs = _decode(model.predict(images, batch_size=64, verbose=0), alphabet)
    missed = [ch for ch, (got, _) in zip(chars, pairs) if got != ch]
    safe = "".join(missed).encode("ascii", "backslashreplace").decode("ascii")
    return len(chars) - len(missed), safe


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train the Latin extended CRNN")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(steps=args.steps, batch_size=args.batch_size, resume=args.resume, lr=args.lr)


if __name__ == "__main__":
    main()
