"""Command line for ocr_tensor."""

from __future__ import annotations

import argparse
from pathlib import Path

from ocr_tensor.pipeline import convert_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read a scanned PDF or image and write DOCX with TensorFlow OCR."
    )
    parser.add_argument("source", type=Path, help="PDF or image path")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output folder (default: output/<name>)")
    parser.add_argument("--dpi", type=int, default=300, help="PDF render DPI (default 300)")
    parser.add_argument(
        "--detector",
        choices=("auto", "lines", "yolo12"),
        default="auto",
        help="auto uses YOLO12 only when models/yolo12-text.pt or --yolo-weights exists",
    )
    parser.add_argument("--yolo-weights", type=Path, default=None, help="Text-trained YOLO12 .pt checkpoint")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--crnn-weights", type=Path, default=None, help="Override the TensorFlow CRNN .h5 weights")
    parser.add_argument("--min-conf", type=float, default=0.0, help="Drop words below this mean character score")
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--format", choices=("both", "docx", "txt"), default="both")
    args = parser.parse_args(argv)

    source = args.source.expanduser().resolve()
    if not source.exists():
        parser.error(f"File not found: {source}")
    output = args.output or (Path("output") / source.stem)
    result = convert_file(
        source,
        output,
        dpi=args.dpi,
        detector=args.detector,
        yolo_weights=args.yolo_weights,
        yolo_conf=args.yolo_conf,
        crnn_weights=args.crnn_weights,
        min_conf=args.min_conf,
        max_pages=args.max_pages,
        write_txt=args.format in ("both", "txt"),
        write_docx=args.format in ("both", "docx"),
    )
    for path in result.files:
        print(path, flush=True)
    return 0
