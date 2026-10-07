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


def test_two_columns_read_down_each_column():
    words = [
        Word("LeftA", 1, Box(30, 30, 280, 16)),
        Word("RightA", 1, Box(430, 30, 280, 16)),
        Word("LeftB", 1, Box(30, 58, 280, 16)),
        Word("RightB", 1, Box(430, 58, 280, 16)),
        Word("LeftC", 1, Box(30, 86, 280, 16)),
        Word("RightC", 1, Box(430, 86, 280, 16)),
        Word("LeftD", 1, Box(30, 114, 280, 16)),
        Word("RightD", 1, Box(430, 114, 280, 16)),
    ]
    text = page_text(words, page_w=800, page_h=200)
    assert text.index("LeftA") < text.index("LeftB") < text.index("RightA")
    assert "RightB" in text


def test_docx_keeps_center_and_columns(tmp_path: Path):
    import zipfile

    from ocr_tensor.docx_out import write_outputs
    from ocr_tensor.layout import build_page

    words = [
        Word("Title", 1, Box(330, 16, 140, 32)),
        Word("LeftA", 1, Box(40, 80, 280, 16)),
        Word("RightA", 1, Box(460, 80, 280, 16)),
        Word("LeftB", 1, Box(40, 108, 280, 16)),
        Word("RightB", 1, Box(460, 108, 280, 16)),
        Word("LeftC", 1, Box(40, 136, 280, 16)),
        Word("RightC", 1, Box(460, 136, 280, 16)),
        Word("LeftD", 1, Box(40, 164, 280, 16)),
        Word("RightD", 1, Box(460, 164, 280, 16)),
    ]
    layout = build_page(words, 800, 240, 96)
    write_outputs([layout.text()], tmp_path, "lay", write_txt=True, write_docx=True, layouts=[layout])
    xml = zipfile.ZipFile(tmp_path / "lay.docx").read("word/document.xml").decode("utf-8")
    assert "Title" in xml
    assert 'w:val="center"' in xml
    assert "<w:tbl>" in xml or "<w:tbl " in xml


def test_docx_roundtrip(tmp_path: Path):
    files = write_outputs(["hello world"], tmp_path, "sample", write_txt=True, write_docx=True)
    names = {p.name for p in files}
    assert "sample.txt" in names
    assert "sample.docx" in names
    assert "sample_page_0001.docx" in names
    assert "hello world" in (tmp_path / "sample.txt").read_text(encoding="utf-8")
