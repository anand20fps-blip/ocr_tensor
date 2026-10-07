"""Keep periods, commas, colons, and hyphens that are smaller than a letter."""

from __future__ import annotations

import cv2
import numpy as np

from ocr_tensor.assemble import Word
from ocr_tensor.repair import repair_word
from ocr_tensor.segment import Box, _gray, _ink_mask

_STRAY = {
    ",": ",",
    ".": ".",
    ":": ":",
    ";": ";",
    "\u02cc": ",",
    "\u00b8": ",",
    "-": "-",
    "\u2010": "-",
    "\u2011": "-",
}


def polish_words(image: np.ndarray, words: list[Word]) -> list[Word]:
    words = [Word(repair_word(word.text), word.conf, word.box) for word in words if word.text]
    words = _glue_tokens(words)
    words = _attach_marks(image, words)
    return _fix_case(words)


def _glue_tokens(words: list[Word]) -> list[Word]:
    ordered = sorted(words, key=lambda word: (word.box.y, word.box.x))
    glued: list[Word] = []
    for word in ordered:
        if glued and _same_line(glued[-1], word) and _sticks(glued[-1].text, word.text):
            glued[-1] = _merge(glued[-1], word, _combine(glued[-1].text, word.text))
            continue
        glued.append(word)
    return glued


def _combine(prev: str, text: str) -> str:
    if text[:1] in ",.;:)]":
        extra = text
        while extra and prev.endswith(extra[0]):
            extra = extra[1:]
        return prev + extra
    if prev.endswith("-"):
        return prev + text
    return prev + text


def _sticks(prev: str, text: str) -> bool:
    if text in _STRAY or (len(text) == 1 and text in _STRAY):
        return True
    if prev.endswith("-") and text[:1].isalpha():
        return True
    if text[:1] in ",.;:)]":
        return True
    return False


def _attach_marks(image: np.ndarray, words: list[Word]) -> list[Word]:
    if not words:
        return words
    heights = sorted(word.box.h for word in words)
    median_h = max(1, heights[len(heights) // 2])
    marks = _find_marks(image, words, median_h)
    words = list(words)
    used: set[int] = set()
    # Hyphens sitting between two words become part of one word.
    for box, kind in marks:
        if kind != "-":
            continue
        left, right = _words_around(box, words, median_h)
        if left is None or id(left) in used:
            continue
        if right is None:
            if not left.text.endswith("-"):
                words = [Word(left.text + "-", left.conf, left.box) if word is left else word for word in words]
            used.add(id(left))
            continue
        if id(right) in used or "-" in left.text:
            continue
        merged = _merge(left, right, left.text + "-" + right.text)
        words = [merged if word is left else word for word in words if word is not right]
        used.add(id(left))
    words = _attach_stops(image, words, median_h)
    return words


def _find_marks(image: np.ndarray, words: list[Word], median_h: int) -> list[tuple[Box, str]]:
    binary = _ink_mask(_gray(image))
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    raw: list[Box] = []
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if h < 2 or w < 2 or area < 4:
            continue
        if h >= median_h * 0.55 and w >= max(3, int(median_h * 0.18)):
            continue
        raw.append(Box(x, y, w, h))
    marks: list[tuple[Box, str]] = []
    consumed: set[int] = set()
    for index, box in enumerate(raw):
        if index in consumed:
            continue
        partner = _colon_partner(box, raw, index, median_h)
        if partner is not None:
            consumed.add(partner)
            top = box if box.y < raw[partner].y else raw[partner]
            bot = raw[partner] if top is box else box
            span = Box(min(top.x, bot.x), top.y, max(top.w, bot.w), bot.y + bot.h - top.y)
            if _host_word(span, words, median_h) is not None:
                marks.append((span, ":"))
            continue
        kind = _kind(box, words, median_h)
        if kind:
            marks.append((box, kind))
    return marks


def _colon_partner(box: Box, raw: list[Box], index: int, median_h: int) -> int | None:
    for other_index, other in enumerate(raw):
        if other_index == index:
            continue
        if abs((box.x + box.w / 2) - (other.x + other.w / 2)) > median_h * 0.28:
            continue
        gap = max(box.y, other.y) - min(box.y + box.h, other.y + other.h)
        if 0 <= gap <= median_h * 0.45 and box.w < median_h * 0.4 and other.w < median_h * 0.4:
            return other_index
    return None


def _kind(box: Box, words: list[Word], median_h: int) -> str | None:
    host = _host_word(box, words, median_h)
    if host is None:
        return None
    neighbor = host.box
    # A dot on i sits inside the letter, above the middle.
    inside = neighbor.x - 1 <= box.x and box.x + box.w <= neighbor.x + neighbor.w + 1
    if inside and box.y + box.h / 2 < neighbor.y + neighbor.h * 0.45:
        return None
    center = box.y + box.h / 2
    if box.w >= box.h * 1.5 and box.h <= median_h * 0.4 and neighbor.y + neighbor.h * 0.2 < center < neighbor.y + neighbor.h * 0.8:
        return "-"
    baseline = neighbor.y + neighbor.h
    if box.y + box.h > baseline + median_h * 0.12 and box.w <= median_h * 0.45:
        return ","
    if abs((box.y + box.h) - baseline) <= median_h * 0.28 and box.w <= median_h * 0.4 and box.h <= median_h * 0.4:
        return "."
    return None


def _host_word(box: Box, words: list[Word], median_h: int) -> Word | None:
    best: Word | None = None
    best_dist = median_h * 0.9
    cy = box.y + box.h / 2
    for word in words:
        if abs((word.box.y + word.box.h / 2) - cy) > median_h * 0.85:
            continue
        if box.x >= word.box.x + word.box.w:
            dist = box.x - (word.box.x + word.box.w)
        elif word.box.x >= box.x + box.w:
            dist = word.box.x - (box.x + box.w)
        else:
            dist = 0
        if dist < best_dist:
            best_dist = dist
            best = word
    return best


def _words_around(box: Box, words: list[Word], median_h: int) -> tuple[Word | None, Word | None]:
    cy = box.y + box.h / 2
    left: Word | None = None
    right: Word | None = None
    left_gap = median_h
    right_gap = median_h
    for word in words:
        if abs((word.box.y + word.box.h / 2) - cy) > median_h * 0.7:
            continue
        if word.box.x + word.box.w <= box.x + 2:
            gap = box.x - (word.box.x + word.box.w)
            if gap < left_gap:
                left_gap = gap
                left = word
        elif word.box.x >= box.x + box.w - 2:
            gap = word.box.x - (box.x + box.w)
            if gap < right_gap:
                right_gap = gap
                right = word
    return left, right


def _attach_stops(image: np.ndarray, words: list[Word], median_h: int) -> list[Word]:
    """A dot, comma, or colon just to the right of a word. Letter-sized ink is ignored."""
    binary = _ink_mask(_gray(image))
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    marks: list[Box] = []
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if area < 4 or h < 2 or w < 2:
            continue
        if h > median_h * 0.45 or w > median_h * 0.4:
            continue
        marks.append(Box(x, y, w, h))
    owned: dict[int, list[Box]] = {}
    hosts: dict[int, Word] = {}
    for mark in marks:
        host: Word | None = None
        best = median_h * 0.3
        cy = mark.y + mark.h / 2
        for word in words:
            if abs((word.box.y + word.box.h / 2) - cy) > median_h * 0.65:
                continue
            gap = mark.x - (word.box.x + word.box.w)
            if -max(3, int(median_h * 0.12)) <= gap < best:
                best = gap
                host = word
        if host is None or not host.text or not host.text[-1].isalpha():
            continue
        owned.setdefault(id(host), []).append(mark)
        hosts[id(host)] = host
    updated = list(words)
    for key, group in owned.items():
        host = hosts[key]
        kind = _stop_kind(group, host, median_h)
        if not kind or host.text.endswith(kind):
            continue
        updated = [Word(host.text + kind, host.conf, host.box) if word is host else word for word in updated]
    return updated


def _stop_kind(marks: list[Box], word: Word, median_h: int) -> str | None:
    if len(marks) >= 2:
        ordered = sorted(marks, key=lambda mark: mark.y)
        top, bot = ordered[0], ordered[-1]
        same_x = abs((top.x + top.w / 2) - (bot.x + bot.w / 2)) <= median_h * 0.25
        stacked = bot.y >= top.y + top.h - 1
        if same_x and stacked:
            return ":"
    mark = min(marks, key=lambda item: item.x)
    baseline = word.box.y + word.box.h
    if mark.h >= mark.w * 1.35 or mark.y + mark.h > baseline + max(2, int(median_h * 0.08)):
        return ","
    if abs((mark.y + mark.h) - baseline) <= median_h * 0.35:
        return "."
    return None


def _fix_case(words: list[Word]) -> list[Word]:
    """A capital that is only x-height tall was not printed as a capital."""
    heights = sorted(word.box.h for word in words if len(word.text) >= 3)
    if not heights:
        return words
    ref = heights[min(len(heights) - 1, int(len(heights) * 0.7))]
    limit = ref * 0.72
    fixed: list[Word] = []
    for word in words:
        text = word.text
        short = word.box.h < limit
        if short and text in {"0", "O"}:
            text = "a"
        elif short and _title_case(text) and len(text) > 3 and " " not in text:
            text = text.lower()
        fixed.append(Word(text, word.conf, word.box) if text != word.text else word)
    return fixed


def _title_case(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 2:
        return False
    return letters[0].isupper() and all(ch.islower() for ch in letters[1:])


def _same_line(left: Word, right: Word) -> bool:
    height = max(left.box.h, right.box.h, 1)
    ly = left.box.y + left.box.h / 2
    ry = right.box.y + right.box.h / 2
    return abs(ly - ry) <= height * 0.6 and right.box.x >= left.box.x - 2


def _merge(left: Word, right: Word, text: str) -> Word:
    x0 = min(left.box.x, right.box.x)
    y0 = min(left.box.y, right.box.y)
    x1 = max(left.box.x + left.box.w, right.box.x + right.box.w)
    y1 = max(left.box.y + left.box.h, right.box.y + right.box.h)
    return Word(text, min(left.conf, right.conf), Box(x0, y0, x1 - x0, y1 - y0))
