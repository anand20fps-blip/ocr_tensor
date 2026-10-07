"""Synthetic word images for the Latin CRNN.

Glyph coverage comes from the fonts on this machine plus Noto Sans when it
has been downloaded. Strings are random character sequences, not a word list.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ocr_tensor.charset import recognizer_alphabet

FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"
_FONT_CACHE: list[tuple[ImageFont.FreeTypeFont, set[str]]] | None = None


def load_fonts(alphabet: str) -> list[tuple[ImageFont.FreeTypeFont, set[str]]]:
    global _FONT_CACHE
    if _FONT_CACHE is not None:
        return _FONT_CACHE
    fonts: list[tuple[ImageFont.FreeTypeFont, set[str]]] = []
    for path in _font_paths():
        try:
            font = ImageFont.truetype(str(path), 36)
        except OSError:
            continue
        covered = {ch for ch in alphabet if _has_glyph(font, ch)}
        if covered:
            fonts.append((font, covered))
    if not fonts:
        raise RuntimeError("No fonts found that can draw the Latin alphabet")
    _FONT_CACHE = fonts
    return fonts


def covered_characters(alphabet: str) -> set[str]:
    covered: set[str] = set()
    for _, chars in load_fonts(alphabet):
        covered |= chars
    return covered


def render_word(text: str, rng: random.Random, *, degrade: bool = True) -> np.ndarray:
    alphabet = recognizer_alphabet()
    fonts = load_fonts(alphabet)
    usable = [(font, chars) for font, chars in fonts if all(ch in chars for ch in text)]
    if not usable:
        usable = fonts
    font, _ = rng.choice(usable)
    size = rng.randint(28, 48)
    sized = ImageFont.truetype(font.path, size)
    probe = Image.new("L", (8, 8), 255)
    draw = ImageDraw.Draw(probe)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=sized)
    width = max(1, right - left)
    height = max(1, bottom - top)
    margin_x = rng.randint(0, max(1, size // 8))
    margin_y = rng.randint(0, max(1, size // 10))
    image = Image.new("L", (width + margin_x * 2 + 4, height + margin_y * 2 + 4), 255)
    ImageDraw.Draw(image).text((margin_x - left, margin_y - top), text, fill=0, font=sized)
    if degrade:
        image = _degrade(image, rng)
    return np.asarray(image)


def random_text(rng: random.Random, alphabet: str, covered: set[str]) -> str:
    common = [ch for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch in covered]
    digits = [ch for ch in "0123456789" if ch in covered]
    rare = [ch for ch in alphabet if ch in covered and ch not in common and ch not in digits]
    kind = rng.random()
    if kind < 0.45 and common:
        pool = common + digits
        return "".join(rng.choice(pool) for _ in range(rng.randint(2, 12)))
    if kind < 0.85 and rare and common:
        body = [rng.choice(common) for _ in range(rng.randint(2, 8))]
        for _ in range(rng.randint(1, 3)):
            body.insert(rng.randrange(len(body) + 1), rng.choice(rare))
        return "".join(body[:16])
    pool = rare or common
    return "".join(rng.choice(pool) for _ in range(rng.randint(1, 4)))


def _degrade(image: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() < 0.7:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.9)))
    arr = np.asarray(image).astype("float32")
    arr += rng.uniform(-18, 18)
    if rng.random() < 0.5:
        arr += np.random.normal(0, rng.uniform(2, 8), size=arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _font_paths() -> list[Path]:
    preferred = [
        "arial.ttf",
        "arialbd.ttf",
        "ariali.ttf",
        "times.ttf",
        "timesbd.ttf",
        "timesi.ttf",
        "georgia.ttf",
        "georgiab.ttf",
        "calibri.ttf",
        "calibrib.ttf",
        "calibrii.ttf",
        "segoeui.ttf",
        "segoeuib.ttf",
        "segoeuii.ttf",
        "cambria.ttc",
        "cour.ttf",
        "pala.ttf",
        "palab.ttf",
        "trebuc.ttf",
        "constan.ttf",
        "sylfaen.ttf",
        "tahoma.ttf",
        "verdana.ttf",
        "comic.ttf",
        "GARA.TTF",
        "garabd.ttf",
        "corbel.ttf",
        "candara.ttf",
        "micross.ttf",
    ]
    windows = Path(r"C:\Windows\Fonts")
    paths = [windows / name for name in preferred if (windows / name).exists()]
    if FONT_DIR.exists():
        paths.extend(sorted(FONT_DIR.glob("*.ttf")))
        paths.extend(sorted(FONT_DIR.glob("*.otf")))
    return paths


def _has_glyph(font: ImageFont.FreeTypeFont, ch: str) -> bool:
    missing = font.getmask("\uffff", mode="1")
    mask = font.getmask(ch, mode="1")
    if mask.size[0] == 0 or mask.size[1] == 0:
        return False
    raw = bytes(mask)
    if raw == bytes(missing):
        return False
    return any(raw)
