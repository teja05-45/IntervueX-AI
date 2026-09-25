from __future__ import annotations

import pytest

from resume_parser import parse_resume_file
from resume_parser.parser import ResumeParseError


def _make_pdf_bytes(text: str) -> bytes:
    import io

    import reportlab  # optional dependency guard

    raise NotImplementedError


def test_parse_empty_bytes_raises():
    with pytest.raises(ResumeParseError, match="empty"):
        parse_resume_file("resume.pdf", b"")


def test_parse_oversized_file_raises():
    big = b"x" * (10 * 1024 * 1024 + 1)
    with pytest.raises(ResumeParseError, match="too large"):
        parse_resume_file("resume.txt", big)


def test_parse_unreadable_pdf_raises_clear_error():
    with pytest.raises(ResumeParseError, match="PDF"):
        parse_resume_file("resume.pdf", b"this is not a real pdf")


def test_parse_unreadable_docx_raises_clear_error():
    with pytest.raises(ResumeParseError, match="DOCX"):
        parse_resume_file("resume.docx", b"not a docx at all")


def test_parse_plain_text_fallback():
    text = "John Doe\nSenior Backend Engineer\n10 years of experience with Python and AWS systems"
    raw, cleaned = parse_resume_file("resume.txt", text.encode("utf-8"))
    assert "John Doe" in raw
    assert "John Doe" in cleaned


def test_parse_normalizes_line_endings():
    text = "line one\r\nline two\r\rline three with plenty of useful resume content here"
    _, cleaned = parse_resume_file("resume.txt", text.encode("utf-8"))
    assert "\r" not in cleaned
    assert "line two" in cleaned


def test_parse_near_empty_text_raises():
    with pytest.raises(ResumeParseError, match="No readable text"):
        parse_resume_file("resume.txt", b"hi")


def test_parse_unicode_text_preserved():
    text = "José García — Ingeniero de Software Sénior con experiencia en sistemas distribuidos"
    _, cleaned = parse_resume_file("resume.txt", text.encode("utf-8"))
    assert "José García" in cleaned


def test_docx_roundtrip():
    try:
        from docx import Document
    except ImportError:
        pytest.skip("python-docx not installed")
    import io

    doc = Document()
    doc.add_paragraph("Jane Smith")
    doc.add_paragraph("Machine Learning Engineer with deep experience in model deployment")
    buf = io.BytesIO()
    doc.save(buf)
    raw, cleaned = parse_resume_file("resume.docx", buf.getvalue())
    assert "Jane Smith" in cleaned


def test_pdf_roundtrip():
    try:
        import reportlab  # noqa: F401
    except ImportError:
        pytest.skip("reportlab not installed")
    import io

    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(100, 750, "Jane Smith Senior Backend Engineer with ten years of experience")
    c.save()
    raw, cleaned = parse_resume_file("resume.pdf", buf.getvalue())
    assert "Jane Smith" in cleaned
