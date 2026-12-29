from dataclasses import dataclass, field
from typing import Any

@dataclass
class ParsedSection:
    content: str
    section: str | None = None
    page_number: int | None = None

@dataclass
class Chunk:
    content: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)
