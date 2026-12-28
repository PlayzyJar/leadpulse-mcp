import sys
from pathlib import Path


def main() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from app.db.rag import get_embedding_provider, ingest_directory
    from app.db.session import get_session_factory, init_db

    init_db()
    embedder = get_embedding_provider()
    with get_session_factory()() as db:
        count = ingest_directory(db, Path("knowledge_base"), embedder)
    print(f"Indexed {count} knowledge chunks into PostgreSQL + pgvector.")


if __name__ == "__main__":
    main()
