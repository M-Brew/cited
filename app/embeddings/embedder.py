from sentence_transformers import SentenceTransformer

from app.config.settings import settings


class Embedder:

    def __init__(self):
        self.model = SentenceTransformer(
            settings.embedding_model
        )
        _check_dimension(self.model)

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            text,
            normalize_embeddings=True,
        )

        return vector.tolist()


def _check_dimension(model: SentenceTransformer) -> None:
    """Fail early if the model's vectors would not fit the chunks.embedding column."""
    # Newer sentence-transformers versions call it get_embedding_dimension; older ones only have the long name.
    get_dimension = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    dimension = get_dimension()

    if dimension != settings.embedding_dimension:
        raise ValueError(
            f"{settings.embedding_model} produces {dimension}-dimension embeddings, "
            f"but EMBEDDING_DIMENSION is {settings.embedding_dimension}. "
            "Set EMBEDDING_DIMENSION to match, then reset the database and re-ingest."
        )
