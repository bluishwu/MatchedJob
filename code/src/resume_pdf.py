"""Render a tailored resume (markdown-ish text) to a clean PDF.

Fixes over the naive renderer:
  - Unicode font (bundled DejaVuSans) so currency/subscripts/symbols render
    instead of black boxes.
  - Name + contact line are centered.
  - Entry headers with a trailing date range are laid out as a 2-column row with
    the date right-aligned.
  - Optional one-page mode (KeepInFrame shrink-to-fit).

Note: we extract plain text from the uploaded resume, so the original PDF's
exact visual design can't be reproduced; this is a clean, ATS-friendly render.
"""
from __future__ import annotations

import os
import re
from io import BytesIO

_FONT = "Helvetica"
_FONT_B = "Helvetica-Bold"
_FONT_READY = False

_DATE_RE = re.compile(
    r"^(.*?\S)\s{1,}((?:\d{1,2}[./])?\d{4}\s*[-–—~]\s*"
    # end of a range: full year, Present/Current/Now, OR an abbreviated 2-digit
    # year (e.g. "2016-17", "2011-12")
    r"(?:Present|Current|present|current|Now|(?:\d{1,2}[./])?\d{4}|\d{2})"
    r"|(?:\d{1,2}[./])?\d{4})\s*$")
_CONTACT_RE = re.compile(r"@|https?://|\b\d{3}[-.\s)]|\.(com|net|io|org)\b|\|")


def _register_font():
    global _FONT, _FONT_B, _FONT_READY
    if _FONT_READY:
        return
    _FONT_READY = True
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        (os.path.join(here, "assets", "fonts", "DejaVuSans.ttf"),
         os.path.join(here, "assets", "fonts", "DejaVuSans-Bold.ttf")),
    ]
    try:
        import matplotlib
        mp = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        candidates.append((os.path.join(mp, "DejaVuSans.ttf"),
                           os.path.join(mp, "DejaVuSans-Bold.ttf")))
    except Exception:
        pass
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    for reg, bold in candidates:
        if os.path.exists(reg) and os.path.exists(bold):
            try:
                pdfmetrics.registerFont(TTFont("RZ", reg))
                pdfmetrics.registerFont(TTFont("RZ-Bold", bold))
                pdfmetrics.registerFontFamily("RZ", normal="RZ", bold="RZ-Bold",
                                              italic="RZ", boldItalic="RZ-Bold")
                _FONT, _FONT_B = "RZ", "RZ-Bold"
                return
            except Exception:
                continue


_FW_CURRENCY = {0xFFE5: "¥", 0xFFE0: "¢", 0xFFE1: "£",
                0xFFE6: "₩", 0x3000: " "}


def _sanitize(text: str) -> str:
    """Map full-width chars (which DejaVuSans lacks) to their half-width forms,
    so e.g. full-width ￥/０ render instead of black boxes. Subscripts/superscripts
    are kept (the font has them)."""
    out = []
    for ch in text:
        o = ord(ch)
        if 0xFF01 <= o <= 0xFF5E:        # full-width ASCII -> ASCII
            out.append(chr(o - 0xFEE0))
        elif o in _FW_CURRENCY:
            out.append(_FW_CURRENCY[o])
        else:
            out.append(ch)
    return "".join(out)


def _escape(text: str) -> str:
    text = _sanitize(text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


# Bullet markers. Level 1 are normal bullets; level 2 (en/em dash) are the
# sub-items resumes nest under a degree or role, e.g. "– GPA: 3.8/4".
_BULLET_L1 = ("- ", "* ", "• ", "‣ ", "◦ ")
_BULLET_L2 = ("– ", "— ")
_BULLETS = _BULLET_L1 + _BULLET_L2

# Document labels that are NOT the person's name — if the resume opens with one of
# these, the real name is the line after it.
_GENERIC_TITLES = {"curriculum vitae", "curriculum vitæ", "cv", "resume", "résumé", "resumé"}


def _is_section(line: str) -> bool:
    s = line.strip()
    if s.startswith("## ") or s.startswith("### "):
        return True
    if s.startswith(_BULLETS):
        return False                      # a bullet is never a section heading
    # Otherwise: a SHORT, mostly-UPPERCASE line is treated as a section label.
    alpha = [c for c in s if c.isalpha()]
    return (2 <= len(s) <= 40 and len(alpha) >= 3
            and sum(c.isupper() for c in alpha) / len(alpha) > 0.85)


def _next_nonempty(lines: list[str], start: int) -> str:
    for ln in lines[start:]:
        if ln.strip():
            return ln.lstrip()
    return ""


def _entry_header(line: str, next_nonempty: str = ""):
    """If `line` is an entry header (role/school/project ending in a date range),
    return its _DATE_RE match, else None. A line qualifies when it ends in a date
    AND either it heads a bulleted entry (the next line is a bullet — a reliable
    structural signal, so long metric-laden headers still count) or it's short
    enough to not be prose. Returns the match so callers can split name|date."""
    m = _DATE_RE.match(line)
    if not m:
        return None
    if next_nonempty.startswith(_BULLETS) or len(m.group(1)) <= 75:
        return m
    return None


def markdown_to_pdf(markdown: str, one_page: bool = False) -> bytes:
    _register_font()
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, KeepInFrame)
    from reportlab.lib import colors
    from reportlab.pdfbase.pdfmetrics import stringWidth

    # one-page => compact LAYOUT (smaller fonts + tighter spacing). Combined with
    # the LLM's content condensation, this fits one page WITHOUT dropping content.
    s = 0.86 if one_page else 1.0
    name = ParagraphStyle("name", fontName=_FONT_B, fontSize=17 * s, leading=20 * s,
                          alignment=TA_CENTER, spaceAfter=2 * s)
    contact = ParagraphStyle("contact", fontName=_FONT, fontSize=9 * s, leading=12 * s,
                             alignment=TA_CENTER, textColor=colors.HexColor("#444444"),
                             spaceAfter=6 * s)
    h2 = ParagraphStyle("h2", fontName=_FONT_B, fontSize=11 * s, leading=14 * s,
                        spaceBefore=8 * s, spaceAfter=3 * s, textColor=colors.HexColor("#1a3c66"))
    body = ParagraphStyle("body", fontName=_FONT, fontSize=9.5 * s, leading=12.5 * s)
    body_b = ParagraphStyle("body_b", parent=body, fontName=_FONT_B)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12 * s, bulletIndent=2 * s)
    subbullet = ParagraphStyle("subbullet", parent=body, leftIndent=26 * s, bulletIndent=14 * s)
    date_r = ParagraphStyle("date_r", parent=body, fontName=_FONT_B, alignment=2)

    lines = markdown.split("\n")
    # find the first non-empty line (name) and an optional contact line after it
    flow = []
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines):
        nm = lines[i].lstrip("# ").strip()
        if nm.lower().strip(":") in _GENERIC_TITLES:
            # "Curriculum Vitae" / "Resume" is a label, not the name — render it
            # small and centered, then take the next line as the actual name.
            flow.append(Paragraph(_escape(nm), contact))
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines):
                nm = lines[i].lstrip("# ").strip()
        flow.append(Paragraph(_escape(nm), name))
        i += 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i < len(lines) and _CONTACT_RE.search(lines[i]):
            # add breathing room around "|" separators (nbsp survives whitespace collapse)
            ctext = re.sub(r"\s*\|\s*", "  |  ", lines[i].strip())
            flow.append(Paragraph(_escape(ctext), contact))
            i += 1

    avail = letter[0] - 1.4 * inch
    body_lines = lines[i:]
    for idx, raw in enumerate(body_lines):
        line = raw.rstrip()
        if not line.strip():
            flow.append(Spacer(1, 3))
            continue
        if line.strip() in {"---", "***", "___"}:
            flow.append(Spacer(1, 4))
            continue
        if _is_section(line):
            flow.append(Paragraph(_escape(line.lstrip("# ").strip()), h2))
            continue
        stripped = line.lstrip()
        if stripped.startswith(_BULLET_L1):
            flow.append(Paragraph(_escape(stripped[2:]), bullet, bulletText="•"))
            continue
        if stripped.startswith(_BULLET_L2):
            flow.append(Paragraph(_escape(stripped[2:]), subbullet, bulletText="•"))
            continue
        m = _entry_header(line, _next_nonempty(body_lines, idx + 1))
        if m:
            head, dates = m.group(1), m.group(2)
            base = body.fontSize
            # Give the date column only as much width as the date needs, so the
            # header gets ALL the remaining space (no big empty gap) and only has
            # to shrink if it's genuinely too long for that wide column.
            date_w = stringWidth(_sanitize(dates), _FONT_B, base) + 8
            right_col = min(max(date_w, 40), avail * 0.42)
            left_col = avail - right_col
            fs = base
            plain = _sanitize(head.replace("**", ""))
            while fs > 6.5 and stringWidth(plain, _FONT_B, fs) > left_col - 2:
                fs -= 0.25
            hstyle = ParagraphStyle("hdr", parent=body_b, fontSize=fs, leading=fs + 2.5)
            left = Paragraph(_escape(head), hstyle)
            right = Paragraph(_escape(dates), date_r)
            tbl = Table([[left, right]], colWidths=[left_col, right_col])
            tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                     ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                     ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                     ("TOPPADDING", (0, 0), (-1, -1), 1),
                                     ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
            flow.append(tbl)
            continue
        flow.append(Paragraph(_escape(line), body))

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                            topMargin=0.5 * inch, bottomMargin=0.5 * inch,
                            leftMargin=0.7 * inch, rightMargin=0.7 * inch)
    if one_page:
        # Keep ALL content (no truncation): compact styles above + a mild shrink
        # to guarantee a single page. Because the LLM already condensed the
        # content, this shrink stays gentle and readable.
        frame_w = letter[0] - 1.4 * inch
        frame_h = letter[1] - 1.0 * inch
        flow = [KeepInFrame(frame_w, frame_h, flow, mode="shrink")]
    doc.build(flow)
    return buffer.getvalue()
