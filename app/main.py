from app.embeddings.embedder import Embedder
from app.generation.llm_client import OllamaClient
from app.generation.pipeline import RAGPipeline
from app.generation.prompt_builder import build_rag_prompt
from app.retrieval.keyword_search import KeywordSearch
from app.retrieval.reranker import Reranker
from app.retrieval.retriever import HybridRetriever
from app.retrieval.vector_search import VectorSearch


def create_retriever(connection) -> HybridRetriever:
    """Build the hybrid retriever (vector + keyword search, fused and reranked).

    connection must come from app.db.connection.get_connection. The caller owns
    it and closes it when done. Loading the embedding and reranker models takes
    a few seconds, so build the retriever once and reuse it.
    """
    return HybridRetriever(
        embedder=Embedder(),
        vector_search=VectorSearch(connection),
        keyword_search=KeywordSearch(connection),
        reranker=Reranker(),
    )


def create_rag_pipeline(connection) -> RAGPipeline:
    """Build the question-answering pipeline: retrieval, then an answer from Ollama with citations.

    Same connection rules as create_retriever.
    """
    return RAGPipeline(
        retriever=create_retriever(connection),
        llm_client=OllamaClient(),
        prompt_builder=build_rag_prompt,
    )
