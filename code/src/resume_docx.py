"""Render the tailored resume (markdown-ish text) to a Word .docx.

Mirrors the PDF renderer's structure: centered name + contact, section headers,
right-aligned entry dates (right tab stop), bullets, and full-width-char
normalization. Word uses its own fonts, so glyph coverage isn't an issue, but we
still sanitize for consistency.
"""
from __future__ import annotations

import re
from io import BytesIO

from .resume_pdf import (_sanitize, _is_section, _CONTACT_RE, _entry_header,
                         _next_nonempty, _BULLET_L1, _BULLET_L2, _GENERIC_TITLES)


def _bullet_para(doc, level: int):
    """A bullet paragraph. Both levels use the round "•" of the "List Bullet"
    style — the built-in "List Bullet 2" renders an ugly ■ in many viewers — and
    level-2 (en/em-dash sub-items) is simply indented one step further in."""
    from docx.shared import Inches
    p = doc.add_paragraph(style="List Bullet")
    if level == 2:
        p.paragraph_format.left_indent = Inches(0.55)
    return p


def _add_runs(paragraph, text, size=None, bold=False, color=None):
    from docx.shared import Pt, RGBColor
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        b = bold
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        run = paragraph.add_run(_sanitize(part))
        run.bold = b
        if size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = RGBColor(*color)


def markdown_to_docx(markdown: str, one_page: bool = False) -> bytes:
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT

    s = 0.86 if one_page else 1.0
    doc = Document()
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Inches(0.5)
        section.left_margin = section.right_margin = Inches(0.7)
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10 * s)
    style.paragraph_format.space_after = Pt(2 * s)
    right_tab = Inches(7.1)  # page width 8.5 - margins 1.4

    lines = markdown.split("\n")
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines):                                   # name
        nm = lines[i].lstrip("# ").strip()
        if nm.lower().strip(":") in _GENERIC_TITLES:     # "Curriculum Vitae" label
            lbl = doc.add_paragraph()
            lbl.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _add_runs(lbl, nm, size=9 * s)
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines):
                nm = lines[i].lstrip("# ").strip()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_runs(p, nm, size=16 * s, bold=True)
        i += 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i < len(lines) and _CONTACT_RE.search(lines[i]):   # contact
            c = doc.add_paragraph()
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _add_runs(c, re.sub(r"\s*\|\s*", "   |   ", lines[i].strip()), size=9 * s)
            i += 1

    body_lines = lines[i:]
    for idx, raw in enumerate(body_lines):
        line = raw.rstrip()
        if not line.strip() or line.strip() in {"---", "***", "___"}:
            continue
        if _is_section(line):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(7 * s)
            _add_runs(p, line.lstrip("# ").strip(), size=11 * s, bold=True, color=(0x1A, 0x3C, 0x66))
            continue
        stripped = line.lstrip()
        if stripped.startswith(_BULLET_L1):
            _add_runs(_bullet_para(doc, 1), stripped[2:])
            continue
        if stripped.startswith(_BULLET_L2):
            _add_runs(_bullet_para(doc, 2), stripped[2:])
            continue
        m = _entry_header(line, _next_nonempty(body_lines, idx + 1))
        if m:
            p = doc.add_paragraph()
            p.paragraph_format.tab_stops.add_tab_stop(right_tab, WD_TAB_ALIGNMENT.RIGHT)
            _add_runs(p, m.group(1), bold=True)
            p.add_run("\t")
            _add_runs(p, m.group(2), bold=True)
            continue
        _add_runs(doc.add_paragraph(), line)

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
