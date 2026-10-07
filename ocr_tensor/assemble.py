"""Turn word boxes and recognized strings into page text."""

from __future__ import annotations

from dataclasses import dataclass

from ocr_tensor.segment import Box


@dataclass(frozen=True)
class Word:
    text: str
    conf: float
    box: Box


def page_text(words: list[Word], *, page_w: int | None = None, page_h: int | None = None, dpi: int = 300) -> str:
    """Reading order from word positions, not from the order words were passed.

    A wide empty gutter keeps columns apart. A larger vertical gap starts a
    new paragraph.
    """
    if not words:
        return ""
    if page_w is None:
        page_w = max(word.box.x + word.box.w for word in words) + 8
    if page_h is None:
        page_h = max(word.box.y + word.box.h for word in words) + 8
    from ocr_tensor.layout import build_page

    return build_page(words, page_w, page_h, dpi).text()
