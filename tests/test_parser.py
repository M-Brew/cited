import pymupdf
import pytest

from app.ingestion.parser import parse_document


def test_markdown_splits_on_headings():
    text = b"Preamble\n# Refunds\nRefund text.\n## Fees\nFee text.\n# Empty\n"
    sections = parse_document(text, "policy.md")

    assert [(s.section, s.content) for s in sections] == [
        (None, "Preamble"),
        ("Refunds", "Refund text."),
        ("Fees", "Fee text."),
    ]


def test_text_is_one_section():
    sections = parse_document(b"  hello world \n", "notes.TXT")
    assert len(sections) == 1 and sections[0].content == "hello world"


def test_pdf_keeps_page_numbers_and_skips_blank_pages():
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "First page")
    doc.new_page()  # blank
    doc.new_page().insert_text((72, 72), "Third page")
    content = doc.tobytes()

    sections = parse_document(content, "file.pdf")
    assert [(s.page_number, s.content) for s in sections] == [(1, "First page"), (3, "Third page")]


@pytest.mark.parametrize(
    ("content", "filename"),
    [(b"data", "sheet.csv"), (b"", "empty.md"), (b"   \n", "blank.txt")],
)
def test_rejects_unsupported_or_empty(content, filename):
    with pytest.raises(ValueError):
        parse_document(content, filename)
