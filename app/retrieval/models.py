from dataclasses import dataclass
from typing import Any


@dataclass
class SearchResult:
    chunk_id: str
    document_version_id: str
    content: str
    metadata: dict[str, Any]
    source_name: str | None = None

    vector_distance: float | None = None
    keyword_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
