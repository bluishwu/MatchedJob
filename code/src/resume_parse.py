"""Resume text extraction: PDF (pdfplumber -> pypdf fallback), DOCX, TXT/MD.

Returns cleaned plain text. Designed to be called on raw bytes so the caller can
cache by file hash and avoid re-parsing the PDF on every Streamlit rerun.
"""
from __future__ import annotations

import re
from io import BytesIO


def extract_text_from_bytes(name: str, data: bytes) -> str:
    name = (name or "").lower()
    if name.endswith(".pdf"):
        return _clean(_extract_pdf(data))
    if name.endswith(".docx"):
        return _clean(_extract_docx(data))
    return _clean(data.decode("utf-8", errors="replace"))


def extract_resume_text(uploaded_file) -> str:
    """Backwards-compatible entry point for a Streamlit UploadedFile."""
    if uploaded_file is None:
        return ""
    return extract_text_from_bytes(uploaded_file.name, uploaded_file.getvalue())


def _extract_pdf(data: bytes) -> str:
    # pdfplumber handles columns/layout better; fall back to pypdf.
    try:
        import pdfplumber
        with pdfplumber.open(BytesIO(data)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        text = "\n".join(pages)
        if text.strip():
            return text
    except Exception:
        pass
    try:
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        return ""


def _extract_docx(data: bytes) -> str:
    try:
        import docx
        document = docx.Document(BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)
    except Exception:
        return ""


def _clean(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r", "\n")
    # de-hyphenate words split across line breaks: "experi-\nence" -> "experience"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # normalize bullet glyphs to "- "
    text = re.sub(r"[•▪◦·‣*]\s*", "- ", text)
    # collapse runs of spaces/tabs
    text = re.sub(r"[ \t]+", " ", text)
    # collapse 3+ newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
