# cited

**Local RAG with hybrid search, reranking and checked citations (Postgres + pgvector + Ollama)**

A question-answering app that runs entirely on your machine. It answers questions from your own documents and cites its sources. Documents go into Postgres as embedded chunks. Each question runs a vector search and a keyword search, the results are merged and reranked, and a local LLM (served by Ollama) writes an answer that cites the chunks it used.

```
$ python -m scripts.ask_question "What is the cancellation fee?"
Annual plans canceled before the end of the 12-month term pay 15% of the remaining unpaid
contract value, capped at 2,500 USD [S1]. Monthly subscriptions have no cancellation fee [S2].

Sources:
  [S1] refund-and-cancellation-policy.md, section: Cancellation fee
  [S2] faq.md, section: How much does it cost to cancel?
```

The sources shown are the ones retrieval actually returns for this question. The answer's wording depends on the model.

## How it works

```
Ingestion   file ─► parse ─► chunk ─► embed ─► Postgres (pgvector + full-text index)

Question    question ─┬─► vector search (pgvector, cosine) ─┐
                      └─► keyword search (Postgres FTS) ────┴─► RRF fusion ─► cross-encoder rerank
                                                                     │
                                         answer + citations ◄── LLM (Ollama) ◄── prompt with top 5 chunks
```

| Stage | Where | What it does |
|---|---|---|
| Parse | [app/ingestion/parser.py](app/ingestion/parser.py) | Reads `.txt`, `.md` and `.pdf`. Markdown is split at headings and each section keeps its heading. PDFs are split by page and keep the page number. |
| Chunk | [app/ingestion/chunker.py](app/ingestion/chunker.py) | Chunks of up to about 500 characters, overlapping by 75. A chunk never spans two sections. |
| Embed | [app/embeddings/embedder.py](app/embeddings/embedder.py) | `all-MiniLM-L6-v2`, giving normalized 384-dimension vectors. |
| Store | [app/ingestion/document_repository.py](app/ingestion/document_repository.py) | Documents have versions keyed by the SHA-256 of their content, with a status of `PENDING → PROCESSING → READY / FAILED`. Re-ingesting unchanged content does nothing. If a worker crashes, its claim expires after 30 minutes. |
| Vector search | [app/retrieval/vector_search.py](app/retrieval/vector_search.py) | Nearest chunks by cosine distance, using an HNSW index. |
| Keyword search | [app/retrieval/keyword_search.py](app/retrieval/keyword_search.py) | Postgres full-text search. A chunk matches if it contains any word of the question (OR), and results are ranked by `ts_rank`. Catches exact terms such as `PAY-408`. |
| Fusion | [app/retrieval/fusion.py](app/retrieval/fusion.py) | Reciprocal Rank Fusion (k = 60) of the top 20 from each search. |
| Rerank | [app/retrieval/reranker.py](app/retrieval/reranker.py) | The cross-encoder `ms-marco-MiniLM-L-6-v2` scores each candidate against the question and keeps the best 5. |
| Prompt | [app/generation/prompt_builder.py](app/generation/prompt_builder.py) | Labels the chunks `S1`…`S5`. Source text is escaped and the model is told to ignore instructions inside sources, as a guard against prompt injection. |
| Answer | [app/generation/pipeline.py](app/generation/pipeline.py) | Calls Ollama (`qwen2.5:3b`), removes citations of sources that don't exist, and attaches the document name, section and page to each citation. |

Only chunks from `READY` versions are searched, so a document that is still being ingested never shows up half-indexed.

## Requirements

- Python 3.10 or newer (tested on 3.14)
- Docker, for Postgres 17 with pgvector
- [Ollama](https://ollama.com), to run the LLM locally

The first run downloads the embedding and reranker models from Hugging Face (about 200 MB). Ollama's `qwen2.5:3b` is about 2 GB.

## Setup

```bash
# 1. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configuration (the defaults work as they are)
cp .env.example .env

# 3. Postgres with pgvector, then the tables
docker compose up -d --wait
python -m scripts.init_db

# 4. The LLM
brew install ollama          # or download it from ollama.com
ollama serve                 # in another terminal; not needed if the Ollama app is running
ollama pull qwen2.5:3b
```

Run every command from the project root, and run scripts with `python -m scripts.<name>` so that `app` can be imported. Settings are read from `.env` in the working directory. Variables already set in your shell take priority.

## Usage

```bash
# Ingest a folder (each supported file in it, not subfolders) or single files
python -m scripts.ingest_document data/documents
python -m scripts.ingest_document path/to/report.pdf notes.md

# Ask a question
python -m scripts.ask_question "What does PAY-408 mean?"

# Score retrieval on the evaluation set
python -m scripts.evaluate_retrieval        # -k 10 to score the top 10
```

Ingesting the same file again does nothing unless its content changed. A changed file becomes a new version of the same document. Older versions stay `READY` and are still searched.

To use the pipeline from Python:

```python
from app.db.connection import get_connection
from app.main import create_rag_pipeline

with get_connection() as conn:
    pipeline = create_rag_pipeline(conn)   # loads the models; build it once and reuse it
    result = pipeline.answer("How long are backups kept?")
    print(result.answer, result.citations)
```

## Sample documents

`data/documents/` holds a test set of 10 documents about a made-up SaaS product, **Bluebird Analytics**: 6 Markdown files, 3 plain-text files and an 8-page PDF, about 170 chunks in total. They cover pricing, refunds, billing errors, API error codes, the SLA, data retention, security, the support runbook, an FAQ and release notes. They were written to exercise each stage:

- **Keyword search:** exact codes such as `PAY-408` and `API v1`.
- **Vector search:** the FAQ says the same things as the policies in different words.
- **Section and page citations:** Markdown sections and PDF pages.
- **Answers that combine documents:** some facts are split across several files.

Questions with clear answers: *What is the cancellation fee?*, *What credit applies at 98.5% uptime?*, *What happens to data after cancellation?*, *When is API v1 sunset?*

## Evaluation

[app/evaluation/retrieval_dataset.py](app/evaluation/retrieval_dataset.py) has 8 questions about the sample documents. Each one lists the passages that answer it, as a document name and an exact phrase. Chunk ids are random UUIDs that change on every re-ingest, so [app/evaluation/runner.py](app/evaluation/runner.py) finds the chunks containing each phrase when it runs. The script then scores the top k results with precision@k, recall@k and reciprocal rank, and writes the details to `data/evaluation/results/`.

Results with the default models (k = 5):

| Mean precision@5 | Mean recall@5 | MRR |
|---|---|---|
| 0.38 | 0.94 | 0.88 |

Precision is low by design. Most questions have only 1–3 relevant chunks, and a question with a single relevant chunk can reach at most 0.2 at k = 5. Recall and MRR are the numbers to watch when you change chunking, models or fusion.

If you edit a sample document or change the chunk size, run `pytest`. `tests/test_retrieval_dataset.py` checks that every evaluation phrase still falls inside a single chunk.

## Tests

```bash
pytest
```

The tests cover parsing, chunking, fusion, metrics, prompt building, citation checking, the ingestion flow and schema rendering. They use fakes for the database, models and LLM, so they need no Docker, Ollama or model downloads, and they finish in under a second.

## Configuration

Set these in `.env` (see [.env.example](.env.example)):

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | `postgresql://rag:rag@localhost:5432/ragdb` | Matches `docker-compose.yml` |
| `POSTGRES_PORT` | `5432` | Host port for the Docker container. Used by `docker compose` only. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | |
| `EMBEDDING_DIMENSION` | `384` | Must match the embedding model's output size |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | |
| `OLLAMA_URL` | `http://localhost:11434` | |
| `LLM_MODEL` | `qwen2.5:3b` | Any model you have pulled in Ollama |

### Changing the embedding model

`scripts/init_db.py` creates the `chunks.embedding` column with `EMBEDDING_DIMENSION` dimensions. The embedder refuses to start if the model's output size doesn't match that setting. To switch models, set both variables, reset the database and ingest again:

```bash
docker compose down -v && docker compose up -d --wait
python -m scripts.init_db
python -m scripts.ingest_document data/documents
```

## Troubleshooting

- **`Bind for 0.0.0.0:5432 failed: port is already allocated`**: another Postgres is using the port. Set `POSTGRES_PORT=5433` in `.env` and change the port in `DATABASE_URL` to match, then run `docker compose up -d` again.
- **`vector type not found in the database`**: the schema hasn't been applied. Run `python -m scripts.init_db`.
- **`Could not get an answer from Ollama: ... Connection refused`**: Ollama isn't running. Start the Ollama app or run `ollama serve`, and check that you ran `ollama pull <LLM_MODEL>`.
- **`ModuleNotFoundError: No module named 'app'`**: run scripts from the project root with `python -m scripts.<name>`, not `python scripts/<name>.py`.
- **`chunks.embedding has N dimensions but EMBEDDING_DIMENSION is M`**: see [Changing the embedding model](#changing-the-embedding-model).

## Project layout

```
app/
  config/settings.py       settings from the environment / .env
  db/                      schema.sql, connection, schema setup
  ingestion/               parser, chunker, repository, ingestion pipeline
  embeddings/embedder.py   sentence-transformers wrapper
  retrieval/               vector search, keyword search, fusion, reranker, hybrid retriever
  generation/              prompt builder, Ollama client, RAG pipeline with citation checking
  evaluation/              metrics, evaluation set, runner
  main.py                  create_retriever / create_rag_pipeline
scripts/                   init_db, ingest_document, ask_question, evaluate_retrieval
tests/                     pytest suite (no external services needed)
data/documents/            sample documents
```
