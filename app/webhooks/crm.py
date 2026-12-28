import hashlib
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.ai.rules import detect_prompt_injection_heuristic, evaluate_lead
from app.ai.schemas import LeadExtraction
from app.config import get_settings
from app.db.models import Lead, WebhookEvent
from app.db.session import get_db
from app.logging_config import get_logger
from app.storage.s3_audit import AuditStorage
from app.webhooks.security import verify_hmac_signature

logger = get_logger("leadpulse.webhooks")
router = APIRouter(tags=["webhooks-and-leads"])

TriageExtractorFn = Callable[[Session, str], tuple[LeadExtraction, bool]]


def _default_fallback_extractor(_: Session, message: str) -> tuple[LeadExtraction, bool]:
    injected = detect_prompt_injection_heuristic(message)
    extraction = LeadExtraction(
        intent="unknown",
        urgency="medium",
        company_size="unknown",
        budget_signal="none",
        prompt_injection_detected=injected,
        cited_doc_ids=[],
        summary=message[:240],
    )
    return extraction, True


_triage_extractor: TriageExtractorFn = _default_fallback_extractor


def set_triage_extractor(fn: TriageExtractorFn) -> None:
    """Register the triage extractor callable used by the CRM webhook handler."""
    global _triage_extractor
    _triage_extractor = fn


def get_triage_extractor() -> TriageExtractorFn:
    """Return the currently registered triage extractor callable."""
    return _triage_extractor


class CRMWebhookPayload(BaseModel):
    event_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")
    source: str = Field(default="hubspot", min_length=1, max_length=64)
    email: str = Field(..., min_length=3, max_length=255)
    company: str = Field(..., min_length=1, max_length=255)
    message: str = Field(..., min_length=1, max_length=5000)

    @field_validator("event_id")
    @classmethod
    def validate_event_id_no_parent_traversal(cls, value: str) -> str:
        if ".." in value:
            raise ValueError("event_id must not contain '..'")
        return value


class LeadResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    event_id: str
    email: str
    company: str
    message: str
    intent: str
    urgency: str
    company_size: str
    budget_signal: str
    prompt_injection_detected: bool
    ai_summary: str
    citations: list[str]
    score: int
    route: str
    sla_hours: int
    llm_fallback_used: bool
    latency_ms: int
    created_at: datetime


class WebhookResponse(BaseModel):
    event_id: str
    duplicate: bool
    status: str
    lead: LeadResponse | None = None


async def get_raw_body(request: Request) -> bytes:
    """Read raw request body bytes asynchronously for sync webhook processing."""
    return await request.body()


@router.post("/webhooks/crm", response_model=WebhookResponse)
def receive_crm_webhook(
    raw_body: bytes = Depends(get_raw_body),
    x_leadpulse_signature: str | None = Header(default=None, alias="X-LeadPulse-Signature"),
    db: Session = Depends(get_db),
):
    """Receive an HMAC-signed CRM webhook, enforce DB idempotency, triage, and audit."""
    started = time.perf_counter()
    settings = get_settings()

    if not verify_hmac_signature(raw_body, x_leadpulse_signature, settings.webhook_secret):
        logger.warning("webhook_invalid_signature")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing HMAC signature",
        )

    try:
        payload = CRMWebhookPayload.model_validate_json(raw_body)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=jsonable_encoder(exc.errors()),
        ) from exc

    payload_hash = hashlib.sha256(raw_body).hexdigest()

    insert_stmt = (
        pg_insert(WebhookEvent)
        .values(
            id=uuid.uuid4(),
            event_id=payload.event_id,
            source=payload.source,
            payload_hash=payload_hash,
            status="processing",
        )
        .on_conflict_do_nothing(index_elements=["event_id"])
        .returning(WebhookEvent.id)
    )
    inserted_id = db.execute(insert_stmt).scalar_one_or_none()
    db.commit()

    if inserted_id is None:
        existing_event = db.scalar(
            select(WebhookEvent).where(WebhookEvent.event_id == payload.event_id)
        )
        if existing_event and existing_event.status == "processed" and existing_event.lead_id:
            existing_lead = db.get(Lead, existing_event.lead_id)
            logger.info(
                "webhook_duplicate_returned",
                extra={"event_id": payload.event_id, "duplicate": True},
            )
            return WebhookResponse(
                event_id=payload.event_id,
                duplicate=True,
                status="processed",
                lead=LeadResponse.model_validate(existing_lead) if existing_lead else None,
            )
        if existing_event and existing_event.status == "failed":
            logger.warning(
                "webhook_duplicate_failed",
                extra={"event_id": payload.event_id, "duplicate": True},
            )
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content={
                    "event_id": payload.event_id,
                    "duplicate": True,
                    "status": "failed",
                    "lead": None,
                },
            )
        logger.info(
            "webhook_duplicate_in_flight",
            extra={"event_id": payload.event_id, "duplicate": True},
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "event_id": payload.event_id,
                "duplicate": True,
                "status": "processing",
                "lead": None,
            },
        )

    try:
        extractor = get_triage_extractor()
        extraction, fallback_used = extractor(db, payload.message)
        if detect_prompt_injection_heuristic(payload.message):
            extraction = extraction.model_copy(update={"prompt_injection_detected": True})
        decision = evaluate_lead(extraction)
        latency_ms = int((time.perf_counter() - started) * 1000)

        lead = Lead(
            event_id=payload.event_id,
            email=payload.email,
            company=payload.company,
            message=payload.message,
            intent=extraction.intent,
            urgency=extraction.urgency,
            company_size=extraction.company_size,
            budget_signal=extraction.budget_signal,
            prompt_injection_detected=extraction.prompt_injection_detected,
            ai_summary=extraction.summary,
            citations=extraction.cited_doc_ids,
            score=decision.score,
            route=decision.route,
            sla_hours=decision.sla_hours,
            llm_fallback_used=fallback_used,
            latency_ms=latency_ms,
        )
        db.add(lead)
        db.flush()

        event_row = db.get(WebhookEvent, inserted_id)
        if event_row is not None:
            event_row.status = "processed"
            event_row.lead_id = lead.id
        db.commit()
        db.refresh(lead)
    except Exception:
        db.rollback()
        event_row = db.get(WebhookEvent, inserted_id)
        if event_row is not None:
            event_row.status = "failed"
            db.commit()
        raise

    date_prefix = datetime.now(timezone.utc).strftime("%Y/%m/%d")
    audit = AuditStorage(
        bucket=settings.aws_s3_bucket,
        region=settings.aws_region,
        local_dir=settings.local_audit_dir,
    )
    try:
        audit.write_json(
            f"audit/webhooks/{date_prefix}/{payload.event_id}.json",
            {
                "event_id": payload.event_id,
                "source": payload.source,
                "payload": payload.model_dump(),
                "decision": decision.model_dump(),
                "llm_fallback_used": fallback_used,
                "latency_ms": latency_ms,
            },
        )
    except Exception as exc:
        logger.warning(
            "audit_write_failed",
            extra={"event_id": payload.event_id, "error": str(exc)},
        )

    logger.info(
        "webhook_processed",
        extra={
            "event_id": payload.event_id,
            "lead_id": str(lead.id),
            "route": lead.route,
            "score": lead.score,
            "llm_fallback_used": fallback_used,
            "latency_ms": latency_ms,
            "duplicate": False,
        },
    )

    return WebhookResponse(
        event_id=payload.event_id,
        duplicate=False,
        status="processed",
        lead=LeadResponse.model_validate(lead),
    )


@router.get("/leads", response_model=list[LeadResponse])
def list_leads(limit: int = 50, db: Session = Depends(get_db)):
    """Return the most recent triaged leads, bounded to [1, 200]."""
    clamped = max(1, min(200, limit))
    leads = db.scalars(select(Lead).order_by(Lead.created_at.desc()).limit(clamped)).all()
    return [LeadResponse.model_validate(item) for item in leads]


@router.get("/leads/{lead_id}", response_model=LeadResponse)
def get_lead(lead_id: uuid.UUID, db: Session = Depends(get_db)):
    """Fetch a single triaged lead by UUID or return 404."""
    lead = db.get(Lead, lead_id)
    if lead is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Lead not found")
    return LeadResponse.model_validate(lead)
