import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Read .env from the working directory (or a parent) before the defaults below are evaluated.
# Variables already set in the environment win over values in .env.
load_dotenv()


@dataclass(frozen=True)
class Settings:
    # Defaults match docker-compose.yml, so the app runs without a .env file.
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://rag:rag@localhost:5432/ragdb"
    )

    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    reranker_model: str = os.getenv(
        "RERANKER_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    ollama_url: str = os.getenv(
        "OLLAMA_URL",
        "http://localhost:11434"
    )

    llm_model: str = os.getenv(
        "LLM_MODEL",
        "qwen2.5:3b"
    )

    # Must equal the embedding model's output size; scripts/init_db.py creates
    # chunks.embedding with this many dimensions.
    embedding_dimension: int = int(
        os.getenv("EMBEDDING_DIMENSION", "384")
    )

settings = Settings()
