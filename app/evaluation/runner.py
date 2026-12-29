from dataclasses import dataclass, field

from app.evaluation.metrics import precision_at_k, recall_at_k, reciprocal_rank
from app.evaluation.retrieval_dataset import EvaluationCase, RelevantPassage


@dataclass
class CaseResult:
    question: str
    kind: str
    relevant_chunk_ids: list[str]
    retrieved_chunk_ids: list[str]
    retrieved_sources: list[str | None]
    precision: float
    recall: float
    reciprocal_rank: float


@dataclass
class EvaluationReport:
    k: int
    cases: list[CaseResult] = field(default_factory=list)

    def mean(self, metric: str) -> float:
        if not self.cases:
            return 0.0
        return sum(getattr(case, metric) for case in self.cases) / len(self.cases)


def find_chunk_ids(connection, passage: RelevantPassage) -> list[str]:
    """Return the ids of READY chunks from the passage's document that contain its phrase.

    Raises ValueError if none do: the document is not ingested, or the phrase is
    split across two chunks or no longer in the document.
    """
    # The chunker joins words with single spaces, so normalize the phrase the same way.
    phrase = " ".join(passage.text.split())
    rows = connection.execute(
        """
        SELECT c.id
        FROM chunks c
        JOIN document_versions v ON v.id = c.document_version_id
        JOIN documents d ON d.id = v.document_id
        WHERE v.status = 'READY'
          AND d.source_name = %s
          AND strpos(c.content, %s) > 0
        ORDER BY c.chunk_index
        """,
        (passage.source_name, phrase),
    ).fetchall()

    if not rows:
        raise ValueError(
            f"No ingested chunk of {passage.source_name} contains {phrase!r}. "
            "Ingest data/documents first, or update the evaluation case."
        )
    return [str(row[0]) for row in rows]


def evaluate_retrieval(retriever, connection, cases: list[EvaluationCase], k: int = 5) -> EvaluationReport:
    """Run every case through the retriever and score its top k chunks."""
    report = EvaluationReport(k=k)

    for case in cases:
        relevant: list[str] = []
        for passage in case.relevant:
            relevant.extend(i for i in find_chunk_ids(connection, passage) if i not in relevant)

        results = retriever.retrieve(case.question, top_k=k)
        retrieved = [result.chunk_id for result in results]
        relevant_set = set(relevant)

        report.cases.append(
            CaseResult(
                question=case.question,
                kind=case.kind,
                relevant_chunk_ids=relevant,
                retrieved_chunk_ids=retrieved,
                retrieved_sources=[result.source_name for result in results],
                precision=precision_at_k(retrieved, relevant_set, k),
                recall=recall_at_k(retrieved, relevant_set, k),
                reciprocal_rank=reciprocal_rank(retrieved, relevant_set),
            )
        )

    return report
