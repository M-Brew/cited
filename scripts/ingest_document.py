import argparse
import sys
from pathlib import Path

from app.embeddings.embedder import Embedder
from app.ingestion.chunker import chunk_sections
from app.ingestion.document_repository import DocumentRepository
from app.ingestion.parser import SUPPORTED_EXTENSIONS, parse_document
from app.ingestion.pipeline import IngestionPipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest .txt, .md and .pdf documents. A folder ingests every supported file in it."
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Files or folders to ingest")
    args = parser.parse_args()

    files = _collect_files(args.paths)
    if not files:
        print("No .txt, .md or .pdf files found.", file=sys.stderr)
        return 1

    repository = DocumentRepository()
    pipeline = IngestionPipeline(
        parser=parse_document,
        chunker=chunk_sections,
        embedder=Embedder(),  # loaded once and shared by every file
        repository=repository,
    )

    failures = 0
    for path in files:
        if not _ingest(pipeline, repository, path):
            failures += 1

    if len(files) > 1:
        print(f"\n{len(files) - failures} of {len(files)} documents ingested.")
    return 1 if failures else 0


def _collect_files(paths: list[Path]) -> list[Path]:
    """Expand folders (not recursively) into their supported files, keeping the given order."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(
                sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
            )
        else:
            files.append(path)
    return files


def _ingest(pipeline: IngestionPipeline, repository: DocumentRepository, path: Path) -> bool:
    """Ingest one file and print its status. Returns False if it failed."""
    try:
        content = path.read_bytes()
    except OSError as exc:
        print(f"{path}: could not read file: {exc}", file=sys.stderr)
        return False

    try:
        version_id = pipeline.ingest(path.name, content)
    except Exception as exc:
        print(f"{path}: ingestion failed: {exc}", file=sys.stderr)
        return False

    version = repository.get_version(version_id)
    note = " (another worker is processing it)" if version["status"] == "PROCESSING" else ""
    print(f"{path}: {version['status']}{note}  document={version['document_id']}  version={version_id}")
    return True


if __name__ == "__main__":
    sys.exit(main())
