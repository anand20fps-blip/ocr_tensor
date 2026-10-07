"""Run detection, TensorFlow recognition, and document export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ocr_tensor.assemble import Word
from ocr_tensor.crnn import recognize_words
from ocr_tensor.docx_out import write_outputs
from ocr_tensor.layout import PageLayout, build_page
from ocr_tensor.marks import BULLET, bullet_indexes
from ocr_tensor.punct import polish_words
from ocr_tensor.raster import load_pages
from ocr_tensor.segment import word_boxes


@dataclass
class ConvertResult:
    pages: list[str]
    files: list[Path]


def convert_file(
    source: Path,
    output_dir: Path,
    *,
    dpi: int = 300,
    detector: str = "auto",
    yolo_weights: Path | None = None,
    yolo_conf: float = 0.25,
    crnn_weights: Path | None = None,
    min_conf: float = 0.0,
    max_pages: int | None = None,
    write_txt: bool = True,
    write_docx: bool = True,
) -> ConvertResult:
    images = load_pages(source, dpi=dpi)
    if max_pages is not None:
        images = images[:max_pages]
    yolo = _maybe_yolo(detector, yolo_weights, yolo_conf)
    texts: list[str] = []
    layouts: list[PageLayout] = []
    for index, image in enumerate(images, start=1):
        print(f"Page {index}/{len(images)}", flush=True)
        regions = yolo.regions(image) if yolo is not None else None
        if yolo is not None and not regions:
            print("  YOLO12 found no text regions on this page.", flush=True)
        boxes = word_boxes(image, regions)
        bullets = bullet_indexes(image, boxes)
        crops = [box.crop(image) for index, box in enumerate(boxes) if index not in bullets]
        recognized = recognize_words(crops, weights=crnn_weights) if crops else []
        words = []
        cursor = 0
        for index, box in enumerate(boxes):
            if index in bullets:
                words.append(Word(text=BULLET, conf=1.0, box=box))
                continue
            text, conf = recognized[cursor]
            cursor += 1
            if text and conf >= min_conf:
                words.append(Word(text=text, conf=conf, box=box))
        words = polish_words(image, words)
        print(f"  {len(words)} words", flush=True)
        layout = build_page(words, image.shape[1], image.shape[0], dpi)
        layouts.append(layout)
        texts.append(layout.text())
    files = write_outputs(
        texts,
        output_dir,
        source.stem,
        write_txt=write_txt,
        write_docx=write_docx,
        layouts=layouts,
    )
    return ConvertResult(pages=texts, files=files)


def _maybe_yolo(detector: str, weights: Path | None, conf: float):
    default = Path(__file__).resolve().parent.parent / "models" / "yolo12-text.pt"
    path = weights
    if detector == "lines":
        return None
    if detector == "auto":
        path = weights or (default if default.exists() else None)
        if path is None:
            print(
                "No text-trained YOLO12 weights at models/yolo12-text.pt. "
                "Using the page segmenter. Pass --yolo-weights to use YOLO12.",
                flush=True,
            )
            return None
    elif detector == "yolo12":
        path = weights or (default if default.exists() else None)
        if path is None:
            raise RuntimeError(
                "YOLO12 needs a text-region checkpoint. "
                "Pass --yolo-weights path\\to\\yolo12-text.pt "
                "(official yolo12n.pt detects objects, not letters)."
            )
    else:
        raise ValueError(f"Unknown detector: {detector}")
    from ocr_tensor.yolo import Yolo12Detector

    print(f"YOLO12 text regions: {path}", flush=True)
    return Yolo12Detector(path, conf=conf)
