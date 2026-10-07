"""Bullets and list numbers, from the shape of the mark rather than one book."""

from __future__ import annotations

import cv2
import numpy as np

from ocr_tensor.segment import Box

BULLET = "\u2022"


def bullet_indexes(image: np.ndarray, boxes: list[Box]) -> set[int]:
    """Small round marks at the start of a line are bullets on any page."""
    if not boxes:
        return set()
    heights = sorted(box.h for box in boxes)
    median_h = heights[len(heights) // 2]
    y_tol = max(4, int(median_h * 0.55))
    chosen: set[int] = set()
    for index, box in enumerate(boxes):
        if not _round_mark(image, box, median_h):
            continue
        if _has_text_to_the_right(box, boxes, y_tol) and not _has_text_to_the_left(box, boxes, y_tol):
            chosen.add(index)
    return chosen


def _round_mark(image: np.ndarray, box: Box, median_h: int) -> bool:
    if median_h <= 0:
        return False
    if box.h > median_h * 0.75 or box.w > median_h * 0.75:
        return False
    if box.h < 4 or box.w < 4:
        return False
    ratio = box.w / box.h
    if ratio < 0.55 or ratio > 1.8:
        return False
    crop = box.crop(image, pad=0)
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    ink = gray < 170
    count = int(ink.sum())
    if count < 6:
        return False
    fill = count / float(ink.size)
    # A printed bullet is a filled disc. A digit or letter leaves more white.
    if fill < 0.55 or fill > 0.9:
        return False
    ys, xs = np.nonzero(ink)
    cy = float(ys.mean())
    cx = float(xs.mean())
    radius = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
    mean_r = float(radius.mean())
    if mean_r < 1:
        return False
    # A filled disc is compact. A letter stroke wanders farther from the centre.
    return float(radius.std()) <= mean_r * 0.62


def _has_text_to_the_right(box: Box, boxes: list[Box], y_tol: int) -> bool:
    cy = box.y + box.h / 2
    right = box.x + box.w
    for other in boxes:
        if other is box:
            continue
        oy = other.y + other.h / 2
        if abs(oy - cy) <= y_tol and other.x >= right - 2 and other.w > box.w:
            return True
    return False


def _has_text_to_the_left(box: Box, boxes: list[Box], y_tol: int) -> bool:
    cy = box.y + box.h / 2
    for other in boxes:
        if other is box:
            continue
        oy = other.y + other.h / 2
        if abs(oy - cy) <= y_tol and other.x + other.w < box.x + 2 and other.h >= box.h * 0.8:
            return True
    return False
