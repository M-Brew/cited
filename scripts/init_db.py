import sys

import psycopg

from app.config.settings import settings
from app.db.setup import initialize_database


def main() -> int:
    try:
        with psycopg.connect(settings.database_url) as conn:
            initialize_database(conn, settings.embedding_dimension)
    except (psycopg.Error, RuntimeError) as exc:
        print(f"Database setup failed: {exc}", file=sys.stderr)
        return 1

    print(f"Database ready (embedding dimension {settings.embedding_dimension}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
