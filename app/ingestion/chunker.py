from app.ingestion.models import Chunk, ParsedSection


def chunk_sections(
    sections: list[ParsedSection],
    chunk_size: int = 500,
    overlap: int = 75,
) -> list[Chunk]:
    """Split sections into overlapping chunks of at most ~chunk_size characters.

    Chunks never span two sections, so each one keeps its section heading and
    page number. Chunk indexes follow the order of the input sections.
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[Chunk] = []
    for section in sections:
        for text in _split_text(section.content, chunk_size, overlap):
            chunks.append(
                Chunk(
                    content=text,
                    chunk_index=len(chunks),
                    metadata={
                        "section": section.section,
                        "page_number": section.page_number,
                    },
                )
            )
    return chunks


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Pack words into chunks, starting each new chunk with the previous one's tail."""
    chunks: list[str] = []
    current: list[str] = []

    for word in text.split():
        if current and len(" ".join([*current, word])) > chunk_size:
            chunks.append(" ".join(current))
            current = _tail(current, overlap)
        current.append(word)

    if current:
        chunks.append(" ".join(current))
    return chunks


def _tail(words: list[str], overlap: int) -> list[str]:
    """Return the trailing words whose combined length fits within overlap."""
    tail: list[str] = []
    for word in reversed(words):
        if len(" ".join([word, *tail])) > overlap:
            break
        tail.insert(0, word)
    return tail
