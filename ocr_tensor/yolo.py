"""YOLO12 text-region detection.

Ultralytics YOLO12 pretrained files (yolo12n.pt and the s/m/l/x sizes) are
COCO object detectors. They do not locate letters. This module loads a
checkpoint and refuses COCO weights so those boxes are never treated as text.
"""

from __future__ import annotations

from pathlib import Path

from ocr_tensor.segment import Box

# Present together only on the COCO detection label set.
_COCO_MARKERS = {"person", "bicycle", "car", "dog"}


class Yolo12Detector:
    def __init__(self, weights: Path, *, conf: float = 0.25) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed. From ocr_tensor run: "
                "pip install -r requirements.txt"
            ) from exc
        self.model = YOLO(str(weights))
        names = {str(v).lower() for v in getattr(self.model, "names", {}).values()}
        if _COCO_MARKERS <= names:
            raise RuntimeError(
                f"{weights} is a COCO object detector (person, car, ...), not a text model. "
                "Train or download a YOLO12 checkpoint whose classes are text regions, "
                "then pass it with --yolo-weights. Until then the page segmenter is used."
            )
        self.conf = conf

    def regions(self, image) -> list[Box]:
        result = self.model.predict(source=image, conf=self.conf, verbose=False)[0]
        boxes: list[Box] = []
        if result.boxes is None or len(result.boxes) == 0:
            return boxes
        xyxy = result.boxes.xyxy.cpu().numpy()
        for x0, y0, x1, y1 in xyxy:
            w = int(round(x1 - x0))
            h = int(round(y1 - y0))
            if w < 4 or h < 4:
                continue
            boxes.append(Box(int(round(x0)), int(round(y0)), w, h))
        return boxes
