"""Load pages from a PDF or an image file as RGB arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}


def load_pages(path: Path, *, dpi: int) -> list[np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_pages(path, dpi=dpi)
    if suffix in IMAGE_SUFFIXES:
        return _image_pages(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _pdf_pages(path: Path, *, dpi: int) -> list[np.ndarray]:
    import pymupdf

    pages: list[np.ndarray] = []
    with pymupdf.open(path) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                arr = arr[:, :, :3]
            elif pix.n == 1:
                arr = np.repeat(arr, 3, axis=2)
            pages.append(np.ascontiguousarray(arr))
    return pages


def _image_pages(path: Path) -> list[np.ndarray]:
    pages: list[np.ndarray] = []
    with Image.open(path) as im:
        n = getattr(im, "n_frames", 1)
        for index in range(n):
            im.seek(index)
            rgb = im.convert("RGB")
            pages.append(np.asarray(rgb))
    return pages
