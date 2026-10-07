"""Rebuild a page's columns, line breaks, and alignment for DOCX."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ocr_tensor.assemble import Word


@dataclass(frozen=True)
class VisualLine:
    text: str
    align: str
    size_pt: float
    indent_in: float
    space_before_pt: float


@dataclass
class Flow:
    lines: list[VisualLine] = field(default_factory=list)


@dataclass
class Columns:
    columns: list[list[VisualLine]] = field(default_factory=list)


@dataclass
class PageLayout:
    page_w: int
    page_h: int
    dpi: int
    blocks: list[Flow | Columns]

    def text(self) -> str:
        """Reading order: a full-width line, then each column top to bottom."""
        paragraphs: list[str] = []
        for block in self.blocks:
            if isinstance(block, Flow):
                paragraphs.extend(_paragraphs(block.lines))
            else:
                for column in block.columns:
                    paragraphs.extend(_paragraphs(column))
        return "\n\n".join(p for p in paragraphs if p)


def build_page(words: list[Word], page_w: int, page_h: int, dpi: int = 300) -> PageLayout:
    if not words:
        return PageLayout(page_w, page_h, dpi, [])
    raw, median_h, gutter = _fragments(words, page_w)
    content_left = min(line.x for line in raw)
    content_right = max(line.x + line.w for line in raw)
    body_h = _body_height(raw, median_h)
    blocks = _blocks(raw, gutter, page_w, content_left, content_right, median_h, body_h, dpi)
    return PageLayout(page_w, page_h, dpi, blocks)


@dataclass
class _Frag:
    words: list[Word]
    x: int
    y: int
    w: int
    h: int

    @property
    def text(self) -> str:
        return join_tokens(word.text for word in self.words if word.text)


def _fragments(words: list[Word], page_w: int) -> tuple[list[_Frag], int, int | None]:
    heights = sorted(word.box.h for word in words)
    median_h = max(1, heights[len(heights) // 2])
    y_tol = max(4, int(median_h * 0.55))
    remaining = sorted(words, key=lambda word: (word.box.y, word.box.x))
    bands: list[list[Word]] = []
    while remaining:
        seed = remaining.pop(0)
        cy = seed.box.y + seed.box.h / 2
        band = [seed]
        still: list[Word] = []
        for word in remaining:
            by = word.box.y + word.box.h / 2
            if abs(by - cy) <= y_tol:
                band.append(word)
                cy = sum(item.box.y + item.box.h / 2 for item in band) / len(band)
            else:
                still.append(word)
        remaining = still
        bands.append(band)
    gutter = _gutter(words, page_w, median_h)
    lines: list[_Frag] = []
    for band in bands:
        lines.extend(_split_band(band, gutter, median_h))
    return lines, median_h, gutter


def _split_band(band: list[Word], gutter: int | None, median_h: int) -> list[_Frag]:
    ordered = sorted(band, key=lambda word: word.box.x)
    if gutter is None:
        return [_frag(ordered)]
    left = [word for word in ordered if word.box.x + word.box.w / 2 < gutter]
    right = [word for word in ordered if word.box.x + word.box.w / 2 >= gutter]
    if not left or not right:
        return [_frag(ordered)]
    gap = min(word.box.x for word in right) - max(word.box.x + word.box.w for word in left)
    # A real column break is a wide hole. A heading that crosses the gutter is not.
    if gap < median_h * 1.3:
        return [_frag(ordered)]
    return [_frag(left), _frag(right)]


def _frag(group: list[Word]) -> _Frag:
    x0 = min(word.box.x for word in group)
    y0 = min(word.box.y for word in group)
    x1 = max(word.box.x + word.box.w for word in group)
    y1 = max(word.box.y + word.box.h for word in group)
    ordered = sorted(group, key=lambda word: word.box.x)
    return _Frag(ordered, x0, y0, x1 - x0, y1 - y0)


def _gutter(words: list[Word], page_w: int, median_h: int) -> int | None:
    """A column gutter is a vertical hole with text on both sides."""
    if page_w < 80 or len(words) < 8:
        return None
    hist = np.zeros(page_w, dtype=np.float64)
    for word in words:
        start = max(0, word.box.x)
        end = min(page_w, word.box.x + word.box.w)
        if end > start:
            hist[start:end] += 1
    kernel = max(9, int(median_h * 0.5))
    if kernel % 2 == 0:
        kernel += 1
    smooth = np.convolve(hist, np.ones(kernel) / kernel, mode="same")
    left_slice = smooth[int(page_w * 0.18) : int(page_w * 0.32)]
    right_slice = smooth[int(page_w * 0.68) : int(page_w * 0.82)]
    left_level = float(np.median(left_slice)) if left_slice.size else 0.0
    right_level = float(np.median(right_slice)) if right_slice.size else 0.0
    plateau = min(left_level, right_level)
    if plateau < 4:
        return None
    lo, hi = int(page_w * 0.32), int(page_w * 0.68)
    below = smooth[lo:hi] < plateau * 0.35
    best: tuple[int, int] | None = None
    index = 0
    while index < len(below):
        if below[index]:
            end = index
            while end < len(below) and below[end]:
                end += 1
            if best is None or end - index > best[1] - best[0]:
                best = (index, end)
            index = end
        else:
            index += 1
    if best is None:
        return None
    if best[1] - best[0] < max(int(median_h * 0.7), int(page_w * 0.012)):
        return None
    return lo + (best[0] + best[1]) // 2


def _body_height(lines: list[_Frag], median_h: int) -> int:
    ordinary = [line.h for line in lines if line.h <= median_h * 1.35]
    if not ordinary:
        return median_h
    ordinary.sort()
    return max(1, ordinary[len(ordinary) // 2])


def _blocks(
    lines: list[_Frag],
    gutter: int | None,
    page_w: int,
    content_left: int,
    content_right: int,
    median_h: int,
    body_h: int,
    dpi: int,
) -> list[Flow | Columns]:
    ordered = sorted(lines, key=lambda line: (line.y, line.x))
    blocks: list[Flow | Columns] = []
    flow: list[_Frag] = []
    columns: list[_Frag] = []

    def flush_flow() -> None:
        if flow:
            blocks.append(
                Flow(
                    _style_column(
                        flow,
                        0,
                        page_w,
                        median_h,
                        body_h,
                        dpi,
                        indent_origin=content_left,
                    )
                )
            )
            flow.clear()

    def flush_columns() -> None:
        if not columns or gutter is None:
            columns.clear()
            return
        left = [line for line in columns if (line.x + line.w / 2) < gutter]
        right = [line for line in columns if (line.x + line.w / 2) >= gutter]
        styled = []
        if left:
            left_edge = min(line.x for line in left)
            right_edge = max(line.x + line.w for line in left)
            styled.append(_style_column(left, left_edge, right_edge, median_h, body_h, dpi))
        if right:
            left_edge = min(line.x for line in right)
            right_edge = max(line.x + line.w for line in right)
            styled.append(_style_column(right, left_edge, right_edge, median_h, body_h, dpi))
        if styled:
            blocks.append(Columns(styled))
        columns.clear()

    for line in ordered:
        if not line.text:
            continue
        if gutter is not None and _is_banner(line, page_w, content_left, content_right, gutter):
            flush_columns()
            flow.append(line)
            continue
        if gutter is None:
            flow.append(line)
            continue
        flush_flow()
        columns.append(line)
    flush_flow()
    flush_columns()
    return blocks


def _is_banner(line: _Frag, page_w: int, content_left: int, content_right: int, gutter: int) -> bool:
    span = max(1, content_right - content_left)
    if line.w >= span * 0.72:
        return True
    if line.x < gutter < line.x + line.w and line.w > span * 0.35:
        return True
    mid = line.x + line.w / 2
    if abs(mid - page_w / 2) <= page_w * 0.06 and line.w < page_w * 0.7:
        return True
    return False


def _style_column(
    lines: list[_Frag],
    left: int,
    right: int,
    median_h: int,
    body_h: int,
    dpi: int,
    indent_origin: int | None = None,
) -> list[VisualLine]:
    ordered = sorted(lines, key=lambda line: line.y)
    styled: list[VisualLine] = []
    prev_bottom: int | None = None
    origin = left if indent_origin is None else indent_origin
    width = max(1, right - left)
    for line in ordered:
        if not line.text:
            continue
        align = _align(line, left, right, width)
        extra_px = line.x - origin
        indent = extra_px / dpi if align == "left" and extra_px > median_h * 0.8 else 0.0
        space = 0.0
        if prev_bottom is not None:
            gap = line.y - prev_bottom
            if gap > median_h * 0.85:
                space = max(0.0, (gap - median_h * 0.25) / dpi * 72)
        size = max(8.0, min(22.0, 11.0 * (line.h / body_h)))
        styled.append(VisualLine(line.text, align, round(size, 1), indent, round(space, 1)))
        prev_bottom = line.y + line.h
    return styled


def _align(line: _Frag, left: int, right: int, width: int) -> str:
    left_margin = line.x - left
    right_margin = right - (line.x + line.w)
    if left_margin > width * 0.12 and right_margin > width * 0.12 and abs(left_margin - right_margin) < width * 0.22:
        return "center"
    if left_margin > width * 0.28 and right_margin < width * 0.08:
        return "right"
    return "left"


def join_tokens(tokens) -> str:
    """Keep hyphens and stick punctuation to the word before it."""
    out = ""
    for token in tokens:
        if not token:
            continue
        if not out:
            out = token
            continue
        if token[:1] in ",.;:)]":
            while token and out.endswith(token[0]):
                token = token[1:]
            out += token
        elif out.endswith("-"):
            out += token
        else:
            out += " " + token
    return out.strip()


def _paragraphs(lines: list[VisualLine]) -> list[str]:
    """Join wrapped lines. A large gap before a line starts a new paragraph."""
    groups: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.space_before_pt > 8 and current:
            groups.append(join_tokens(current))
            current = []
        current.append(line.text)
    if current:
        groups.append(join_tokens(current))
    return groups
