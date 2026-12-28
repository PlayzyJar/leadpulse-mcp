import uuid
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from app.ai.rules import evaluate_lead
from app.ai.schemas import (
    BudgetSignalType,
    CompanySizeType,
    IntentType,
    LeadExtraction,
    UrgencyType,
)
from app.db.models import Lead
from app.db.rag import get_embedding_provider, hybrid_search_rag
from app.db.session import get_session_factory


class ConsultLeadInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    identifier: str = Field(..., min_length=1, max_length=255)


class RagSearchInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


def consultar_lead(
    identifier: Annotated[str, Field(min_length=1, max_length=255)],
) -> dict[str, Any]:
    """Read-only lookup of a triaged lead by UUID or email address."""
    validated = ConsultLeadInput(identifier=identifier)
    session_factory = get_session_factory()
    with session_factory() as db:
        lead = None
        try:
            lead_uuid = uuid.UUID(validated.identifier)
            lead = db.get(Lead, lead_uuid)
        except ValueError:
            lead = db.scalar(
                select(Lead)
                .where(Lead.email == validated.identifier)
                .order_by(Lead.created_at.desc())
                .limit(1)
            )

        if lead is None:
            return {"found": False, "lead": None}

        return {
            "found": True,
            "lead": {
                "id": str(lead.id),
                "event_id": lead.event_id,
                "email": lead.email,
                "company": lead.company,
                "intent": lead.intent,
                "urgency": lead.urgency,
                "company_size": lead.company_size,
                "budget_signal": lead.budget_signal,
                "prompt_injection_detected": lead.prompt_injection_detected,
                "ai_summary": lead.ai_summary,
                "citations": lead.citations,
                "score": lead.score,
                "route": lead.route,
                "sla_hours": lead.sla_hours,
                "llm_fallback_used": lead.llm_fallback_used,
                "latency_ms": lead.latency_ms,
            },
        }


def buscar_politica_rag(
    query: Annotated[str, Field(min_length=3, max_length=500)],
    top_k: Annotated[int, Field(ge=1, le=10)] = 4,
) -> dict[str, Any]:
    """Read-only Hybrid RAG search (pgvector + FTS + RRF) over corporate policies."""
    validated = RagSearchInput(query=query, top_k=top_k)
    embedder = get_embedding_provider()
    with get_session_factory()() as db:
        chunks = hybrid_search_rag(db, validated.query, embedder, top_k=validated.top_k)
    return {
        "query": validated.query,
        "count": len(chunks),
        "chunks": [c.model_dump() for c in chunks],
    }


def simular_score_lead(
    intent: IntentType,
    urgency: UrgencyType,
    company_size: CompanySizeType,
    budget_signal: BudgetSignalType,
    prompt_injection_detected: bool = False,
) -> dict[str, Any]:
    """Pure read-only simulation of deterministic lead scoring and routing."""
    extraction = LeadExtraction(
        intent=intent,
        urgency=urgency,
        company_size=company_size,
        budget_signal=budget_signal,
        prompt_injection_detected=prompt_injection_detected,
        cited_doc_ids=[],
        summary="MCP simulation",
    )
    decision = evaluate_lead(extraction)
    return decision.model_dump()


def create_mcp_server() -> FastMCP:
    """Create and configure the read-only LeadPulse FastMCP server."""
    mcp = FastMCP("leadpulse-mcp")
    readonly_annotations = ToolAnnotations(readOnlyHint=True, destructiveHint=False)
    mcp.tool(annotations=readonly_annotations)(consultar_lead)
    mcp.tool(annotations=readonly_annotations)(buscar_politica_rag)
    mcp.tool(annotations=readonly_annotations)(simular_score_lead)
    return mcp


def main() -> None:
    """Run the LeadPulse MCP server over stdio transport."""
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
