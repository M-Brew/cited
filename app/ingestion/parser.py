import re
from pathlib import Path

import pymupdf

from app.ingestion.models import ParsedSection

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.*)$")


def parse_document(
    content: bytes,
    filename: str,
) -> list[ParsedSection]:
    """Extract ordered text sections from a .txt, .md or .pdf file."""

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension or filename}")
    
    if not content:
        raise ValueError(f"Document is empty: {filename}")

    if extension == ".pdf":
        sections = _parse_pdf(content)
    elif extension == ".md":
        sections = _parse_markdown(content.decode("utf-8"))
    else:
        sections = _parse_text(content.decode("utf-8"))

    if not sections:
        raise ValueError(f"No text could be extracted from: {filename}")
    return sections


def _parse_text(text: str) -> list[ParsedSection]:
    text = text.strip()
    return [ParsedSection(content=text)] if text else []


def _parse_markdown(text: str) -> list[ParsedSection]:
    
    """Split on headings so each section keeps the heading directly above it."""
    
    sections: list[ParsedSection] = []
    heading: str | None = None
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append(ParsedSection(content=body, section=heading))

    for line in text.splitlines():
        match = HEADING_PATTERN.match(line)
        if match:
            flush()
            heading = match.group(1).strip()
            lines = []
        else:
            lines.append(line)
    flush()

    return sections


def _parse_pdf(content: bytes) -> list[ParsedSection]:
    
    """Return one section per non-empty page, keeping 1-based page numbers."""
    
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        return [
            ParsedSection(content=text, page_number=number)
            for number, page in enumerate(doc, start=1)
            if (text := page.get_text().strip())
        ]
