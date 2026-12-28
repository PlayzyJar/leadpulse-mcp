import json
import logging

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect, text

from app.config import Settings
from app.db.session import get_engine
from app.logging_config import JsonFormatter


def test_health_returns_200_when_db_is_healthy(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"


def test_health_returns_503_when_db_check_fails(client, monkeypatch):
    monkeypatch.setattr("app.main.check_db_health", lambda: False)
    response = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"] == "error"


def test_database_schema_and_pgvector_extension_exist():
    engine = get_engine()
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"webhook_events", "leads", "knowledge_chunks"}.issubset(tables)

    with engine.connect() as conn:
        ext = conn.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        ).scalar()
    assert ext == "vector"


def test_json_formatter_outputs_single_line_structured_json():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="leadpulse.test",
        level=logging.INFO,
        pathname="test.py",
        lineno=10,
        msg="lead_triaged",
        args=(),
        exc_info=None,
    )
    record.event_id = "evt-123"
    record.latency_ms = 42
    record.timestamp = "spoofed-timestamp"
    record.level = "CRITICAL"
    record.logger = "spoofed.logger"
    rendered = formatter.format(record)
    assert "\n" not in rendered
    parsed = json.loads(rendered)
    assert parsed["message"] == "lead_triaged"
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "leadpulse.test"
    assert parsed["timestamp"] != "spoofed-timestamp"
    assert parsed["event_id"] == "evt-123"
    assert parsed["latency_ms"] == 42
    assert "timestamp" in parsed


def test_settings_reject_blank_or_default_webhook_secret_outside_local_or_test(monkeypatch):
    monkeypatch.delenv("WEBHOOK_SECRET", raising=False)

    for bad_secret in ("", "   ", "dev-webhook-secret-change-me"):
        with pytest.raises(ValidationError):
            Settings(app_env="production", webhook_secret=bad_secret, _env_file=None)

    prod_ok = Settings(
        app_env="production",
        webhook_secret="strong-prod-secret-value",
        _env_file=None,
    )
    assert prod_ok.webhook_secret == "strong-prod-secret-value"

    local_default = Settings(
        app_env="local",
        webhook_secret="dev-webhook-secret-change-me",
        _env_file=None,
    )
    assert local_default.webhook_secret == "dev-webhook-secret-change-me"
