import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import ValidationError
from sqlalchemy import func, select

from app.db.models import Lead
from app.db.rag import DeterministicHashEmbeddingProvider, ingest_directory
from app.mcp_server.server import (
    buscar_politica_rag,
    consultar_lead,
    create_mcp_server,
    simular_score_lead,
)


def _extract_tool_payload(call_result: object) -> dict:
    """Normalize FastMCP call_tool return value into a Python dict."""
    if isinstance(call_result, tuple):
        _, structured = call_result
        return structured
    if isinstance(call_result, list) and call_result:
        return json.loads(call_result[0].text)
    raise AssertionError(f"Unexpected call_tool result type: {type(call_result)!r}")


async def test_mcp_server_registers_exactly_three_readonly_tools():
    server = create_mcp_server()
    tools = await server.list_tools()
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"consultar_lead", "buscar_politica_rag", "simular_score_lead"}

    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.readOnlyHint is True
        assert tool.annotations.destructiveHint is False

    by_name = {tool.name: tool for tool in tools}
    consult_props = by_name["consultar_lead"].inputSchema["properties"]
    assert consult_props["identifier"]["minLength"] == 1
    assert consult_props["identifier"]["maxLength"] == 255

    rag_props = by_name["buscar_politica_rag"].inputSchema["properties"]
    assert rag_props["query"]["minLength"] == 3
    assert rag_props["query"]["maxLength"] == 500
    assert rag_props["top_k"]["minimum"] == 1
    assert rag_props["top_k"]["maximum"] == 10


def test_consultar_lead_finds_by_email_and_uuid_and_handles_missing(db_session):
    lead = Lead(
        event_id="evt-mcp-1",
        email="ceo@cliente.com.br",
        company="Cliente SA",
        message="Plano Enterprise",
        intent="purchase",
        urgency="high",
        company_size="enterprise",
        budget_signal="strong",
        prompt_injection_detected=False,
        ai_summary="Lead Enterprise qualificado",
        citations=["policy-sla-enterprise"],
        score=100,
        route="enterprise_sales",
        sla_hours=2,
        llm_fallback_used=False,
        latency_ms=120,
    )
    db_session.add(lead)
    db_session.commit()

    by_email = consultar_lead("ceo@cliente.com.br")
    assert by_email["found"] is True
    assert by_email["lead"]["score"] == 100
    assert by_email["lead"]["route"] == "enterprise_sales"

    by_id = consultar_lead(str(lead.id))
    assert by_id["found"] is True
    assert by_id["lead"]["email"] == "ceo@cliente.com.br"

    missing = consultar_lead("naoexiste@x.com")
    assert missing == {"found": False, "lead": None}

    with pytest.raises(ValueError):
        consultar_lead("")
    with pytest.raises(ValueError):
        consultar_lead("   ")


def test_consultar_lead_returns_most_recent_for_duplicate_email(db_session):
    now = datetime.now(timezone.utc)
    older = Lead(
        event_id="evt-mcp-old",
        email="repeat@cliente.com.br",
        company="Cliente SA",
        message="Contato inicial",
        intent="demo",
        urgency="low",
        company_size="smb",
        budget_signal="none",
        prompt_injection_detected=False,
        ai_summary="Contato antigo",
        citations=[],
        score=40,
        route="self_service",
        sla_hours=48,
        llm_fallback_used=False,
        latency_ms=100,
        created_at=now - timedelta(minutes=5),
    )
    newer = Lead(
        event_id="evt-mcp-new",
        email="repeat@cliente.com.br",
        company="Cliente SA",
        message="Upgrade Enterprise imediato",
        intent="purchase",
        urgency="high",
        company_size="enterprise",
        budget_signal="strong",
        prompt_injection_detected=False,
        ai_summary="Contato mais recente",
        citations=["policy-sla-enterprise"],
        score=100,
        route="enterprise_sales",
        sla_hours=2,
        llm_fallback_used=False,
        latency_ms=110,
        created_at=now,
    )
    db_session.add(older)
    db_session.add(newer)
    db_session.commit()

    result = consultar_lead("  repeat@cliente.com.br  ")
    assert result["found"] is True
    assert result["lead"]["event_id"] == "evt-mcp-new"
    assert result["lead"]["score"] == 100


def test_buscar_politica_rag_returns_grounded_chunks_and_validates_bounds(db_session):
    ingest_directory(db_session, Path("knowledge_base"), DeterministicHashEmbeddingProvider())
    result = buscar_politica_rag("LGPD criptografia SSO", top_k=3)
    assert result["count"] >= 1
    assert any(item["doc_id"] == "policy-security-lgpd" for item in result["chunks"])

    with pytest.raises(ValueError):
        buscar_politica_rag("ab", top_k=3)
    with pytest.raises(ValueError):
        buscar_politica_rag("   ab   ", top_k=3)
    with pytest.raises(ValueError):
        buscar_politica_rag("LGPD", top_k=99)
    with pytest.raises(ValueError):
        buscar_politica_rag("LGPD", top_k=0)


def test_simular_score_lead_runs_deterministic_rules_without_db_writes(db_session):
    before_count = db_session.scalar(select(func.count()).select_from(Lead))

    res = simular_score_lead(
        intent="purchase",
        urgency="high",
        company_size="enterprise",
        budget_signal="strong",
        prompt_injection_detected=False,
    )
    assert res["score"] == 100
    assert res["route"] == "enterprise_sales"
    assert res["sla_hours"] == 2

    quarantined = simular_score_lead(
        intent="purchase",
        urgency="high",
        company_size="enterprise",
        budget_signal="strong",
        prompt_injection_detected=True,
    )
    assert quarantined["score"] == 0
    assert quarantined["route"] == "security_quarantine"

    with pytest.raises(ValidationError):
        simular_score_lead(
            intent="invalid_intent",  # type: ignore[arg-type]
            urgency="high",
            company_size="enterprise",
            budget_signal="strong",
        )

    after_count = db_session.scalar(select(func.count()).select_from(Lead))
    assert after_count == before_count


async def test_mcp_protocol_call_tool_dispatches_and_validates(db_session):
    ingest_directory(db_session, Path("knowledge_base"), DeterministicHashEmbeddingProvider())
    lead = Lead(
        event_id="evt-mcp-proto",
        email="proto@empresa.com.br",
        company="Proto Corp",
        message="Queremos contratar plano enterprise",
        intent="purchase",
        urgency="high",
        company_size="enterprise",
        budget_signal="strong",
        prompt_injection_detected=False,
        ai_summary="Enterprise purchase",
        citations=["policy-sla-enterprise"],
        score=100,
        route="enterprise_sales",
        sla_hours=2,
        llm_fallback_used=False,
        latency_ms=95,
    )
    db_session.add(lead)
    db_session.commit()

    server = create_mcp_server()

    sim_raw = await server.call_tool(
        "simular_score_lead",
        {
            "intent": "demo",
            "urgency": "medium",
            "company_size": "mid_market",
            "budget_signal": "moderate",
        },
    )
    sim_payload = _extract_tool_payload(sim_raw)
    assert sim_payload == {"score": 68, "route": "commercial_sdr", "sla_hours": 8}

    consult_raw = await server.call_tool(
        "consultar_lead",
        {"identifier": "proto@empresa.com.br"},
    )
    consult_payload = _extract_tool_payload(consult_raw)
    assert consult_payload["found"] is True
    assert consult_payload["lead"]["id"] == str(lead.id)

    rag_raw = await server.call_tool(
        "buscar_politica_rag",
        {"query": "LGPD criptografia SSO", "top_k": 2},
    )
    rag_payload = _extract_tool_payload(rag_raw)
    assert rag_payload["count"] >= 1
    assert rag_payload["chunks"][0]["doc_id"] == "policy-security-lgpd"

    with pytest.raises(ToolError):
        await server.call_tool(
            "simular_score_lead",
            {
                "intent": "hack",
                "urgency": "high",
                "company_size": "enterprise",
                "budget_signal": "strong",
            },
        )
