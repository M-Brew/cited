import argparse
import sys

import requests

from app.db.connection import get_connection
from app.main import create_rag_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask a question about the ingested documents.")
    parser.add_argument("question", help="The question to ask")
    args = parser.parse_args()

    with get_connection() as conn:
        pipeline = create_rag_pipeline(conn)

        try:
            result = pipeline.answer(args.question)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
        except requests.RequestException as exc:
            print(f"Could not get an answer from Ollama: {exc}", file=sys.stderr)
            return 1

    print(result.answer)

    if result.citations:
        print("\nSources:")
        for citation in result.citations:
            print(f"  [{citation.source_id}] {_describe(citation)}")
    return 0


def _describe(citation) -> str:
    parts = [citation.source_name or "unknown document"]
    if citation.section:
        parts.append(f"section: {citation.section}")
    if citation.page_number is not None:
        parts.append(f"page {citation.page_number}")
    return ", ".join(parts)


if __name__ == "__main__":
    sys.exit(main())
