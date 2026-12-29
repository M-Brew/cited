from dataclasses import dataclass, field


@dataclass
class Citation:
    source_id: str  # "S1", "S2", ... as used in the prompt and the answer
    chunk_id: str
    document_version_id: str
    source_name: str | None = None
    section: str | None = None
    page_number: int | None = None


@dataclass
class RAGAnswer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
