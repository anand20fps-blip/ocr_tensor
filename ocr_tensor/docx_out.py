"""Write recognized pages to DOCX and TXT."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from ocr_tensor.layout import Columns, Flow, PageLayout, VisualLine

_ALIGN = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
}


def write_outputs(
    pages: list[str],
    output_dir: Path,
    stem: str,
    *,
    write_txt: bool,
    write_docx: bool,
    layouts: list[PageLayout] | None = None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if write_txt:
        txt_path = output_dir / f"{stem}.txt"
        body = "\n\n".join(f"--- page {i} ---\n{text}" for i, text in enumerate(pages, start=1))
        txt_path.write_text(body + ("\n" if body else ""), encoding="utf-8")
        written.append(txt_path)
    if write_docx:
        if layouts:
            written.append(_write_layout_doc(layouts, output_dir / f"{stem}.docx"))
            pages_dir = output_dir / "pages"
            pages_dir.mkdir(parents=True, exist_ok=True)
            for i, layout in enumerate(layouts, start=1):
                written.append(_write_layout_doc([layout], pages_dir / f"{stem}_page_{i:04d}.docx"))
        else:
            written.append(_write_docx(pages, output_dir / f"{stem}.docx", page_breaks=True))
            pages_dir = output_dir / "pages"
            pages_dir.mkdir(parents=True, exist_ok=True)
            for i, text in enumerate(pages, start=1):
                written.append(_write_docx([text], pages_dir / f"{stem}_page_{i:04d}.docx", page_breaks=False))
    return written


def _write_docx(pages: list[str], path: Path, *, page_breaks: bool) -> Path:
    doc = Document()
    _set_normal(doc)
    for index, text in enumerate(pages):
        if page_breaks and index:
            doc.add_page_break()
        chunks = text.split("\n\n") if text.strip() else [""]
        for chunk in chunks:
            doc.add_paragraph(chunk)
    return _safe_save(doc, path)


def _write_layout_doc(layouts: list[PageLayout], path: Path) -> Path:
    doc = Document()
    _set_normal(doc)
    section = doc.sections[0]
    for index, layout in enumerate(layouts):
        if index:
            section = doc.add_section(WD_SECTION.NEW_PAGE)
        _setup_section(section, layout)
        _add_layout(doc, layout)
    return _safe_save(doc, path)


def _set_normal(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.paragraph_format.space_before = Pt(0)
    style.paragraph_format.space_after = Pt(0)


def _setup_section(section, layout: PageLayout) -> None:
    if layout.page_w > 0 and layout.page_h > 0 and layout.dpi > 0:
        section.page_width = Inches(layout.page_w / layout.dpi)
        section.page_height = Inches(layout.page_h / layout.dpi)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)
    section.top_margin = Inches(0.5)
    section.bottom_margin = Inches(0.5)


def _add_layout(doc: Document, layout: PageLayout) -> None:
    if not layout.blocks:
        doc.add_paragraph("")
        return
    usable = section_width_in(doc) 
    for block in layout.blocks:
        if isinstance(block, Flow):
            for line in block.lines:
                _add_line(doc, line)
        elif isinstance(block, Columns) and block.columns:
            _add_columns(doc, block, usable)


def section_width_in(doc: Document) -> float:
    section = doc.sections[-1]
    return (section.page_width - section.left_margin - section.right_margin) / 914400


def _add_columns(doc: Document, block: Columns, usable_in: float) -> None:
    count = len(block.columns)
    table = doc.add_table(rows=1, cols=count)
    table.autofit = False
    _clear_borders(table)
    width = max(usable_in, 1.0)
    each = width / count
    table.allow_autofit = False
    _set_table_width(table, width)
    for index, lines in enumerate(block.columns):
        cell = table.cell(0, index)
        _set_cell_width(cell, each)
        first = True
        for line in lines:
            paragraph = cell.paragraphs[0] if first else cell.add_paragraph()
            first = False
            _style_paragraph(paragraph, line)
        if first:
            cell.paragraphs[0].text = ""
    doc.add_paragraph("")


def _add_line(doc: Document, line: VisualLine) -> None:
    _style_paragraph(doc.add_paragraph(), line)


def _style_paragraph(paragraph, line: VisualLine) -> None:
    paragraph.alignment = _ALIGN.get(line.align, WD_ALIGN_PARAGRAPH.LEFT)
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(line.space_before_pt)
    fmt.space_after = Pt(0)
    fmt.line_spacing = 1.0
    if line.indent_in > 0.05 and line.align == "left":
        fmt.left_indent = Inches(min(line.indent_in, 1.5))
    run = paragraph.add_run(line.text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(line.size_pt)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")


def _clear_borders(table) -> None:
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "nil")
        element.set(qn("w:sz"), "0")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "auto")
        borders.append(element)
    table._tbl.tblPr.append(borders)


def _set_table_width(table, inches: float) -> None:
    tbl_w = table._tbl.tblPr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        table._tbl.tblPr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(int(inches * 1440)))
    tbl_w.set(qn("w:type"), "dxa")


def _set_cell_width(cell, inches: float) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(inches * 1440)))
    tc_w.set(qn("w:type"), "dxa")


def _safe_save(doc: Document, path: Path) -> Path:
    try:
        doc.save(path)
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_new{path.suffix}")
        doc.save(alt)
        print(f"  {path.name} is open. Wrote {alt.name} instead.", flush=True)
        return alt
