"""Find word boxes on a scanned page.

YOLO12 checkpoints trained on text return regions. Inside each region (or on
the whole page when no text checkpoint is loaded) words are separated with a
binarized projection so the character model sees one word at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    def shift(self, dx: int, dy: int) -> Box:
        return Box(self.x + dx, self.y + dy, self.w, self.h)

    def crop(self, image: np.ndarray, pad: int = 2) -> np.ndarray:
        h, w = image.shape[:2]
        x0 = max(0, self.x - pad)
        y0 = max(0, self.y - pad)
        x1 = min(w, self.x + self.w + pad)
        y1 = min(h, self.y + self.h + pad)
        return image[y0:y1, x0:x1]


def word_boxes(image: np.ndarray, regions: list[Box] | None = None) -> list[Box]:
    """Return word boxes in reading order.

    ``regions`` are optional text-region boxes (from YOLO12). Each region is
    segmented on its own so a multi-column page stays in column order.
    """
    if not regions:
        return _words_in_image(image)
    words: list[Box] = []
    for region in _reading_order(regions):
        crop = region.crop(image, pad=0)
        if crop.size == 0:
            continue
        for word in _words_in_image(crop):
            words.append(word.shift(region.x, region.y))
    return words


def _words_in_image(image: np.ndarray) -> list[Box]:
    gray = _gray(image)
    binary = _ink_mask(gray)
    # Horizontal close joins broken strokes. A short vertical close joins
    # dots and accents (�, ?, �) to the letter without bridging word spaces.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = _join_diacritics(binary)
    components = _components(binary)
    if not components:
        return []
    heights = sorted(b.h for b in components)
    # Small dots pull the median down and then letter gaps look like word spaces.
    median_h = heights[min(len(heights) - 1, int(len(heights) * 0.65))]
    min_h = max(8, int(median_h * 0.45))
    glyphs = [b for b in components if b.h >= min_h]
    if not glyphs:
        return []
    words = _group_glyphs_into_words(glyphs, median_h)
    words = _split_internal_spaces(binary, words)
    return _reading_order(words)


def _group_glyphs_into_words(glyphs: list[Box], median_h: int) -> list[Box]:
    """Merge letter boxes into words.

    On a printed line most gaps are inside words and a few are spaces. The
    space threshold sits above the typical letter gap and below the word gap.
    """
    lines = _cluster_lines(glyphs)
    words: list[Box] = []
    for line in lines:
        ordered = sorted(line, key=lambda b: b.x)
        gaps = [b.x - (a.x + a.w) for a, b in zip(ordered, ordered[1:])]
        gap_limit = _word_gap_limit(gaps, median_h)
        punct_limit = max(gap_limit, int(median_h * 0.55))
        group = [ordered[0]]
        for box, gap in zip(ordered[1:], gaps):
            narrow = box.w <= max(4, int(median_h * 0.5)) and box.h <= int(median_h * 0.9)
            if gap <= gap_limit or (narrow and 0 <= gap <= punct_limit):
                group.append(box)
            else:
                words.append(_union(group))
                group = [box]
        words.append(_union(group))
    return words


def _word_gap_limit(gaps: list[int], median_h: int) -> int:
    positive = sorted(g for g in gaps if g > 0)
    if not positive:
        return max(2, int(median_h * 0.25))
    typical = positive[len(positive) // 2]
    # A word space is wider than a letter gap, but tight book type can be
    # only a little wider, so cap the threshold against the letter height.
    adaptive = max(2, int(round(typical * 2.2)))
    cap = max(3, int(median_h * 0.35))
    return min(adaptive, cap)


def _split_internal_spaces(binary: np.ndarray, words: list[Box]) -> list[Box]:
    """Break a box when a gap inside it is a word space, not a letter space."""
    split: list[Box] = []
    for word in words:
        crop = binary[word.y : word.y + word.h, word.x : word.x + word.w]
        if crop.size == 0 or word.w < 12:
            split.append(word)
            continue
        ink = (crop > 0).any(axis=0)
        gaps: list[tuple[int, int]] = []
        start = None
        for index, filled in enumerate(ink):
            if not filled and start is None:
                start = index
            elif filled and start is not None:
                if index - start >= 4 and start > 1 and index < word.w - 1:
                    gaps.append((start, index - start))
                start = None
        if not gaps:
            split.append(word)
            continue
        widest = max(length for _, length in gaps)
        limit = max(8, int(word.h * 0.25))
        others = sorted(length for _, length in gaps if length < widest)
        if others and widest < others[len(others) // 2] * 2.2:
            split.append(word)
            continue
        if widest < limit:
            split.append(word)
            continue
        cuts = [0]
        for start, length in gaps:
            if length >= limit:
                cuts.append(start + length // 2)
        cuts.append(word.w)
        for left, right in zip(cuts, cuts[1:]):
            if right - left >= 3:
                split.append(Box(word.x + left, word.y, right - left, word.h))
    return split


def _union(boxes: list[Box]) -> Box:
    x0 = min(b.x for b in boxes)
    y0 = min(b.y for b in boxes)
    x1 = max(b.x + b.w for b in boxes)
    y1 = max(b.y + b.h for b in boxes)
    return Box(x0, y0, x1 - x0, y1 - y0)


def _join_diacritics(binary: np.ndarray) -> np.ndarray:
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    heights = [
        int(stats[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, n)
        if int(stats[i, cv2.CC_STAT_AREA]) > 8
    ]
    if not heights:
        return binary
    heights.sort()
    median_h = heights[len(heights) // 2]
    reach = max(2, int(median_h * 0.22))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, reach))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    block = 31 if min(gray.shape[:2]) >= 31 else 15
    if block % 2 == 0:
        block += 1
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        12,
    )


def _components(binary: np.ndarray, *, min_h: int = 8, min_w: int = 3) -> list[Box]:
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    page_h, page_w = binary.shape[:2]
    boxes: list[Box] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if h < min_h or w < min_w:
            continue
        if h > page_h * 0.35 or w > page_w * 0.98 and h > page_h * 0.2:
            continue
        if area < min_h * min_w * 0.35:
            continue
        boxes.append(Box(x, y, w, h))
    return boxes


def _reading_order(boxes: list[Box]) -> list[Box]:
    if not boxes:
        return []
    lines = _cluster_lines(boxes)
    # A wide empty gutter splits columns. Otherwise one column.
    columns = _cluster_columns(lines)
    ordered: list[Box] = []
    for column in columns:
        column_lines = sorted(column, key=lambda line: min(b.y for b in line))
        for line in column_lines:
            ordered.extend(sorted(line, key=lambda b: b.x))
    return ordered


def _cluster_lines(boxes: list[Box]) -> list[list[Box]]:
    heights = sorted(b.h for b in boxes)
    median_h = heights[min(len(heights) - 1, int(len(heights) * 0.65))]
    tol = max(6, int(median_h * 0.6))
    page_w = max(b.x + b.w for b in boxes)
    # A column gutter is much wider than the space between words.
    split_gap = max(int(median_h * 2.4), int(page_w * 0.045))
    remaining = sorted(boxes, key=lambda b: (b.y, b.x))
    lines: list[list[Box]] = []
    while remaining:
        seed = remaining.pop(0)
        cy = seed.y + seed.h / 2
        line = [seed]
        still: list[Box] = []
        for box in remaining:
            by = box.y + box.h / 2
            if abs(by - cy) <= tol:
                line.append(box)
                cy = sum(b.y + b.h / 2 for b in line) / len(line)
            else:
                still.append(box)
        remaining = still
        ordered = sorted(line, key=lambda b: b.x)
        group = [ordered[0]]
        for prev, box in zip(ordered, ordered[1:]):
            if box.x - (prev.x + prev.w) > split_gap:
                lines.append(group)
                group = [box]
            else:
                group.append(box)
        lines.append(group)
    return lines


def _cluster_columns(lines: list[list[Box]]) -> list[list[list[Box]]]:
    """Group lines into columns when a vertical gutter is wider than a word gap."""
    spans = []
    for line in lines:
        x0 = min(b.x for b in line)
        x1 = max(b.x + b.w for b in line)
        spans.append((x0, x1, line))
    spans.sort(key=lambda item: item[0])
    if len(spans) < 2:
        return [[line for _, _, line in spans]]
    page_w = max(x1 for _, x1, _ in spans)
    gutter = max(40, int(page_w * 0.06))
    columns: list[list[list[Box]]] = [[spans[0][2]]]
    for (prev_x0, prev_x1, _), (x0, x1, line) in zip(spans, spans[1:]):
        if x0 - prev_x1 > gutter and (x1 - x0) < page_w * 0.75:
            columns.append([line])
        else:
            columns[-1].append(line)
    return columns
