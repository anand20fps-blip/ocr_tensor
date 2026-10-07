"""Write recognized pages to DOCX and TXT."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt


def write_outputs(
    pages: list[str],
    output_dir: Path,
    stem: str,
    *,
    write_txt: bool,
    write_docx: bool,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if write_txt:
        txt_path = output_dir / f"{stem}.txt"
        body = "\n\n".join(f"--- page {i} ---\n{text}" for i, text in enumerate(pages, start=1))
        txt_path.write_text(body + ("\n" if body else ""), encoding="utf-8")
        written.append(txt_path)
    if write_docx:
        written.append(_write_docx(pages, output_dir / f"{stem}.docx", page_breaks=True))
        pages_dir = output_dir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        for i, text in enumerate(pages, start=1):
            written.append(_write_docx([text], pages_dir / f"{stem}_page_{i:04d}.docx", page_breaks=False))
    return written


def _write_docx(pages: list[str], path: Path, *, page_breaks: bool) -> Path:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    for index, text in enumerate(pages):
        if page_breaks and index:
            doc.add_page_break()
        chunks = text.split("\n\n") if text.strip() else [""]
        for chunk in chunks:
            doc.add_paragraph(chunk)
    return _safe_save(doc, path)


def _safe_save(doc: Document, path: Path) -> Path:
    try:
        doc.save(path)
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_new{path.suffix}")
        doc.save(alt)
        print(f"  {path.name} is open. Wrote {alt.name} instead.", flush=True)
        return alt
