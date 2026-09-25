from __future__ import annotations

import io
import os
from typing import Tuple

import pdfplumber
from docx import Document


class ResumeParseError(ValueError):
    """Raised when a resume file cannot be parsed into usable text."""


# Refuse to buffer more than this many bytes of an uploaded resume (10 MB).
MAX_RESUME_BYTES = 10 * 1024 * 1024

# A resume that extracts to less than this many non-whitespace characters is
# treated as empty rather than being forwarded to role extraction.
MIN_USEFUL_TEXT_CHARS = 30

PDF_EXTENSION = ".pdf"
DOCX_EXTENSIONS = {".docx", ".doc"}


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
    except Exception as exc:
        raise ResumeParseError(f"Could not read PDF file: {exc}") from exc
    return "\n".join(pages)


def _extract_text_from_docx(file_bytes: bytes) -> str:
    # python-docx expects a file-like object
    try:
        document = Document(io.BytesIO(file_bytes))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    except Exception as exc:
        raise ResumeParseError(f"Could not read DOCX file: {exc}") from exc
    return "\n".join(paragraphs)


def _clean_text(text: str) -> str:
    cleaned = text.replace("\r", "\n")
    lines = [line.strip() for line in cleaned.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def parse_resume_file(filename: str, file_bytes: bytes) -> Tuple[str, str]:
    """
    Parse a resume file (PDF or DOCX or plain text) and return a tuple:
      (raw_text, cleaned_text)
    Raises ResumeParseError for empty, oversized, or unreadable files.
    """
    if not file_bytes:
        raise ResumeParseError("The uploaded file is empty.")

    if len(file_bytes) > MAX_RESUME_BYTES:
        raise ResumeParseError(
            f"Resume file is too large (limit {MAX_RESUME_BYTES // (1024 * 1024)} MB)."
        )

    _, ext = os.path.splitext((filename or "").lower())

    if ext == PDF_EXTENSION:
        raw = _extract_text_from_pdf(file_bytes)
    elif ext in DOCX_EXTENSIONS:
        raw = _extract_text_from_docx(file_bytes)
    else:
        # Fallback: treat as plain text
        raw = file_bytes.decode("utf-8", errors="ignore")

    cleaned = _clean_text(raw)
    if len(cleaned) < MIN_USEFUL_TEXT_CHARS:
        raise ResumeParseError(
            "No readable text found in the resume. Scanned/image-only PDFs are not supported."
        )
    return raw, cleaned
