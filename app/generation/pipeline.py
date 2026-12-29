import re

from app.generation.models import Citation, RAGAnswer

NO_RESULTS_ANSWER = "I couldn't find any information about that in the available documents."

# A bracketed group of source ids, e.g. "[S1]" or "[S1, S3]", with the whitespace before it.
CITATION_GROUP = re.compile(r"(\s*)\[\s*(S\d+(?:\s*,\s*S\d+)*)\s*\]")


class RAGPipeline:

    def __init__(
        self,
        retriever,
        llm_client,
        prompt_builder,
    ):
        self.retriever = retriever            # HybridRetriever
        self.llm_client = llm_client          # OllamaClient: .generate(prompt) -> str
        self.prompt_builder = prompt_builder  # build_rag_prompt(question, chunks) -> str

    def answer(self, question: str, document_version_ids=None) -> RAGAnswer:
        """Answer the question from the documents and return the answer with its citations.

        document_version_ids is passed to the retriever (None = all READY versions).
        """
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")

        chunks = self.retriever.retrieve(question, document_version_ids=document_version_ids)
        if not chunks:
            return RAGAnswer(answer=NO_RESULTS_ANSWER)

        # The prompt builder labels the chunks S1, S2, ... in this order.
        sources = {f"S{i}": chunk for i, chunk in enumerate(chunks, start=1)}
        prompt = self.prompt_builder(question, chunks)
        raw_answer = self.llm_client.generate(prompt)

        answer, cited_ids = _validate_citations(raw_answer, sources.keys())
        citations = [_to_citation(source_id, sources[source_id]) for source_id in cited_ids]
        return RAGAnswer(answer=answer, citations=citations)


def _validate_citations(text: str, valid_ids) -> tuple[str, list[str]]:
    """Drop citations of sources that don't exist and return the cited ids in order.

    Groups are rewritten as separate brackets, so "[S1, S9]" with S9 unknown becomes "[S1]".
    """
    valid_ids = set(valid_ids)
    cited: list[str] = []

    def keep_valid(match: re.Match) -> str:
        ids = [i for i in re.findall(r"S\d+", match.group(2)) if i in valid_ids]
        cited.extend(i for i in ids if i not in cited)
        if not ids:
            return ""  # drop the group and the space before it
        return match.group(1) + "".join(f"[{i}]" for i in ids)

    return CITATION_GROUP.sub(keep_valid, text), cited


def _to_citation(source_id: str, chunk) -> Citation:
    return Citation(
        source_id=source_id,
        chunk_id=chunk.chunk_id,
        document_version_id=chunk.document_version_id,
        source_name=chunk.source_name,
        section=chunk.metadata.get("section"),
        page_number=chunk.metadata.get("page_number"),
    )
