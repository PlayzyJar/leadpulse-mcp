import os
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

os.environ.setdefault(
    "DATABASE_URL", "postgresql+psycopg://leadpulse:leadpulse@db:5432/leadpulse"
)
os.environ.setdefault("WEBHOOK_SECRET", "test-webhook-secret")
os.environ.setdefault("EMBEDDING_PROVIDER", "deterministic")
os.environ.setdefault("LLM_PROVIDER", "fallback")
os.environ.setdefault("LOCAL_AUDIT_DIR", "/tmp/leadpulse-test-audit")

from app.config import get_settings
from app.db.session import get_engine, get_session_factory, init_db
from app.main import create_app


@pytest.fixture(scope="session", autouse=True)
def setup_database() -> Generator[None, None, None]:
    get_settings.cache_clear()
    engine = get_engine()
    init_db(engine)
    yield


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    factory = get_session_factory()
    session = factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture(autouse=True)
def clean_tables() -> Generator[None, None, None]:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE webhook_events, leads, knowledge_chunks CASCADE"))
    yield


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client
