from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import SearchResult


class HybridRetriever:

    def __init__(
        self,
        embedder,
        vector_search,
        keyword_search,
        reranker,
    ):
        self.embedder = embedder
        self.vector_search = vector_search
        self.keyword_search = keyword_search
        self.reranker = reranker

    def retrieve(
        self,
        question,
        top_k=5,
        candidate_limit=20,
        document_version_ids=None,
    ) -> list[SearchResult]:
        """Return the top_k chunks for the question, best first.

        Each search returns up to candidate_limit results; after fusion, the best
        candidate_limit of them go to the reranker. document_version_ids is passed
        to both searches unchanged (None = all READY versions).
        """
        query_vector = self.embedder.embed_query(question)

        vector_results = self.vector_search.search(
            query_vector,
            limit=candidate_limit,
            document_version_ids=document_version_ids,
        )
        keyword_results = self.keyword_search.search(
            question,
            limit=candidate_limit,
            document_version_ids=document_version_ids,
        )

        candidates = reciprocal_rank_fusion([vector_results, keyword_results])
        return self.reranker.rerank(question, candidates[:candidate_limit], top_k=top_k)
