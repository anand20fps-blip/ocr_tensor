"""Segmenter and page-text assembly, without TensorFlow."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocr_tensor.assemble import Word, page_text
from ocr_tensor.docx_out import write_outputs
from ocr_tensor.segment import Box, word_boxes


def _sample_image() -> np.ndarray:
    image = Image.new("RGB", (900, 240), "white")
    draw = ImageDraw.Draw(image)
    font_path = Path(r"C:\Windows\Fonts\arial.ttf")
    font = ImageFont.truetype(str(font_path), 42) if font_path.exists() else ImageFont.load_default()
    draw.text((40, 40), "hello world", fill="black", font=font)
    draw.text((40, 130), "line two", fill="black", font=font)
    return np.asarray(image)


def test_word_boxes_find_both_lines():
    boxes = word_boxes(_sample_image())
    tops = sorted({b.y // 40 for b in boxes})
    assert len(tops) >= 2
    first_line = [b for b in boxes if b.y < 100]
    assert len(first_line) >= 2


def test_page_text_joins_words_and_splits_paragraphs():
    words = [
        Word("hello", 0.9, Box(10, 10, 40, 20)),
        Word("world", 0.9, Box(60, 10, 40, 20)),
        Word("next", 0.9, Box(10, 80, 40, 20)),
    ]
    assert page_text(words) == "hello world\n\nnext"


def test_docx_roundtrip(tmp_path: Path):
    files = write_outputs(["hello world"], tmp_path, "sample", write_txt=True, write_docx=True)
    names = {p.name for p in files}
    assert "sample.txt" in names
    assert "sample.docx" in names
    assert "sample_page_0001.docx" in names
    assert "hello world" in (tmp_path / "sample.txt").read_text(encoding="utf-8")
