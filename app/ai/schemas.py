from typing import Literal

from pydantic import BaseModel, Field

IntentType = Literal["purchase", "demo", "support", "partnership", "spam", "unknown"]
UrgencyType = Literal["high", "medium", "low"]
CompanySizeType = Literal["enterprise", "mid_market", "smb", "unknown"]
BudgetSignalType = Literal["strong", "moderate", "none"]
RouteType = Literal[
    "enterprise_sales",
    "commercial_sdr",
    "self_service",
    "support_triage",
    "security_quarantine",
]


class LeadExtraction(BaseModel):
    intent: IntentType
    urgency: UrgencyType
    company_size: CompanySizeType
    budget_signal: BudgetSignalType
    prompt_injection_detected: bool = False
    cited_doc_ids: list[str] = Field(default_factory=list)
    summary: str = Field(..., max_length=500)


class TriageDecision(BaseModel):
    score: int = Field(..., ge=0, le=100)
    route: RouteType
    sla_hours: int = Field(..., ge=1)


class RetrievedChunk(BaseModel):
    doc_id: str
    title: str
    chunk_index: int
    content: str
    rrf_score: float
    vector_rank: int | None = None
    fts_rank: int | None = None
