"""Recognizer alphabet taken from pdf_to_document's Latin extended set.

Spaces are not labels. The segmenter inserts them between words. Every other
character in ``ocr_allowlist()`` is a class the TensorFlow model can emit,
including capitals, punctuation, accents, and Turkish letters.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_WHITESPACE = set(" \t\n\r")


_ALPHABET: str | None = None


def recognizer_alphabet() -> str:
    global _ALPHABET
    if _ALPHABET is None:
        allow = _load_allowlist()
        _ALPHABET = "".join(ch for ch in allow if ch not in _WHITESPACE)
    return _ALPHABET


def _load_allowlist() -> str:
    path = (
        Path(__file__).resolve().parents[2]
        / "pdf_to_document"
        / "src"
        / "pdf_extract"
        / "latin_charset.py"
    )
    spec = importlib.util.spec_from_file_location("pdf_extract_latin_charset", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Latin charset from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ocr_allowlist()
