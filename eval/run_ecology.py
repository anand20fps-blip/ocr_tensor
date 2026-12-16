"""OCR Ecology.pdf from page 2 and score it against the Abby text."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf

from ocr_tensor.assemble import Word, page_text
from ocr_tensor.crnn import recognize_words
from ocr_tensor.docx_out import _write_docx
from ocr_tensor.segment import word_boxes

PDF = Path(r"D:\ocr\datasets\ING_4503\Ecology.pdf")
ABBY = Path(r"D:\ocr\pdf_to_document\output\Ecology_abby_review\ocr_b\Ecology.txt")
OUT = Path(r"D:\ocr\ocr_tensor\output\Ecology_from_p2")
DPI = 300
TOKEN = re.compile(r"[0-9A-Za-z\u00c0-\u024f\u1e00-\u1eff']+")
ACCENT = re.compile(r"[\u00c0-\u024f\u1e00-\u1eff]")


def abby_pages(text: str) -> dict[int, str]:
    parts = re.split(r"----- Page (\d+) -----\n", text)
    out: dict[int, str] = {}
    it = iter(parts[1:])
    for num, body in zip(it, it):
        out[int(num)] = body
    return out


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.casefold()


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text)


def overlap(truth: list[str], pred: list[str]) -> int:
    return sum((Counter(truth) & Counter(pred)).values())


def render(page: pymupdf.Page) -> np.ndarray:
    pix = page.get_pixmap(dpi=DPI, alpha=False)
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        image = image[:, :, :3]
    return np.ascontiguousarray(image)


def main() -> None:
    doc = pymupdf.open(PDF)
    OUT.mkdir(parents=True, exist_ok=True)
    pages: dict[int, str] = {}
    for number in range(2, doc.page_count + 1):
        image = render(doc[number - 1])
        boxes = word_boxes(image)
        recognized = recognize_words([box.crop(image) for box in boxes]) if boxes else []
        words = [
            Word(text, conf, box)
            for box, (text, conf) in zip(boxes, recognized)
            if text
        ]
        pages[number] = page_text(words)
        print(f"page {number}/{doc.page_count} words {len(words)}", flush=True)

    body = "\n\n".join(f"--- page {n} ---\n{pages[n]}" for n in sorted(pages))
    txt = OUT / "Ecology.txt"
    txt.write_text(body + "\n", encoding="utf-8")
    _write_docx([pages[n] for n in sorted(pages)], OUT / "Ecology.docx", page_breaks=True)
    print(txt, flush=True)

    abby = abby_pages(ABBY.read_text(encoding="utf-8"))
    exact_hit = exact_t = exact_p = 0
    fold_hit = fold_t = fold_p = 0
    acc_hit = acc_t = acc_p = 0
    acc_words = acc_word_hit = 0
    rows: list[tuple[float, int, int]] = []
    for number in sorted(pages):
        if number not in abby:
            continue
        truth, pred = abby[number], pages[number]
        t_tok, p_tok = tokens(truth), tokens(pred)
        hit = overlap(t_tok, p_tok)
        exact_hit += hit
        exact_t += len(t_tok)
        exact_p += len(p_tok)
        fhit = overlap([fold(w) for w in t_tok], [fold(w) for w in p_tok])
        fold_hit += fhit
        fold_t += len(t_tok)
        fold_p += len(p_tok)
        t_acc, p_acc = ACCENT.findall(truth), ACCENT.findall(pred)
        acc_hit += overlap(t_acc, p_acc)
        acc_t += len(t_acc)
        acc_p += len(p_acc)
        for word in t_tok:
            if ACCENT.search(word):
                acc_words += 1
        pred_acc_words = Counter(w for w in p_tok if ACCENT.search(w))
        for word in t_tok:
            if ACCENT.search(word) and pred_acc_words[word]:
                pred_acc_words[word] -= 1
                acc_word_hit += 1
        recall = fhit / len(t_tok) if t_tok else 1.0
        rows.append((recall, number, len(t_tok)))

    def line(label: str, hit: int, truth: int, pred: int) -> None:
        recall = hit / truth if truth else 0.0
        precision = hit / pred if pred else 0.0
        print(f"{label} recall {recall:.3f}  precision {precision:.3f}  ({hit}/{truth})")

    print("---")
    print(f"pages {len(rows)} skipped page 1")
    line("exact words      ", exact_hit, exact_t, exact_p)
    line("folded words     ", fold_hit, fold_t, fold_p)
    line("accent characters", acc_hit, acc_t, acc_p)
    print(f"accent words      recall {acc_word_hit / acc_words if acc_words else 0:.3f}  ({acc_word_hit}/{acc_words})")
    rows.sort()
    print("worst pages", [(n, round(r, 3), toks) for r, n, toks in rows[:8]])
    print("best pages", [(n, round(r, 3), toks) for r, n, toks in rows[-5:]])


if __name__ == "__main__":
    main()
