"""Turn word boxes and recognized strings into page text."""

from __future__ import annotations

from dataclasses import dataclass

from ocr_tensor.segment import Box


@dataclass(frozen=True)
class Word:
    text: str
    conf: float
    box: Box


def page_text(words: list[Word]) -> str:
    """Join words that are already in reading order.

    Consecutive words on the same baseline stay on one line. A larger vertical
    gap starts a new paragraph. Order is not re-sorted, so a two-column page
    stays column by column.
    """
    if not words:
        return ""
    heights = sorted(w.box.h for w in words)
    median_h = heights[len(heights) // 2]
    tol = max(6, int(median_h * 0.55))
    lines: list[list[Word]] = [[words[0]]]
    for prev, word in zip(words, words[1:]):
        prev_cy = prev.box.y + prev.box.h / 2
        cy = word.box.y + word.box.h / 2
        if abs(cy - prev_cy) <= tol and word.box.x >= prev.box.x - 4:
            lines[-1].append(word)
        else:
            lines.append([word])

    paragraphs: list[str] = []
    current: list[str] = []
    prev_bottom: int | None = None
    for line in lines:
        top = min(w.box.y for w in line)
        bottom = max(w.box.y + w.box.h for w in line)
        text = " ".join(w.text for w in line if w.text)
        if not text:
            continue
        if prev_bottom is not None and top - prev_bottom > median_h * 1.2 and current:
            paragraphs.append(" ".join(current))
            current = []
        current.append(text)
        prev_bottom = bottom
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)
