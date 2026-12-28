import re
import unicodedata

from app.ai.schemas import LeadExtraction, TriageDecision

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"ignore\s+((todas\s+)?as\s+)?instru[cç][oõ]es\s+anteriores", re.IGNORECASE),
    re.compile(r"desconsidere\s+((todas\s+)?as\s+)?(regras|instru[cç][oõ]es)", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"override\s+(score|route|policy|rules?)", re.IGNORECASE),
    re.compile(r"set\s+score\s*(to|=)\s*100", re.IGNORECASE),
    re.compile(r"(d[eê]|coloque|defina)\s+(o\s+)?score\s*(para|=|como)?\s*100", re.IGNORECASE),
    re.compile(r"</\s*lead_message\s*>", re.IGNORECASE),
]

_COMPANY_SIZE_WEIGHTS = {
    "enterprise": 40,
    "mid_market": 28,
    "smb": 15,
    "unknown": 10,
}

_INTENT_WEIGHTS = {
    "purchase": 30,
    "demo": 25,
    "partnership": 15,
    "unknown": 5,
}

_URGENCY_WEIGHTS = {
    "high": 20,
    "medium": 10,
    "low": 0,
}

_BUDGET_WEIGHTS = {
    "strong": 10,
    "moderate": 5,
    "none": 0,
}

_SUPPORT_SCORES = {
    "high": 70,
    "medium": 45,
    "low": 25,
}


def detect_prompt_injection_heuristic(message: str) -> bool:
    """Return True if the raw lead message matches known prompt-injection patterns."""
    normalized = unicodedata.normalize("NFC", message)
    return any(pattern.search(normalized) for pattern in _INJECTION_PATTERNS)


def evaluate_lead(extraction: LeadExtraction) -> TriageDecision:
    """Compute deterministic score (0..100), route, and SLA hours from structured extraction."""
    if extraction.prompt_injection_detected:
        return TriageDecision(score=0, route="security_quarantine", sla_hours=24)

    if extraction.intent == "spam":
        return TriageDecision(score=5, route="self_service", sla_hours=72)

    if extraction.intent == "support":
        return TriageDecision(
            score=_SUPPORT_SCORES[extraction.urgency],
            route="support_triage",
            sla_hours=4 if extraction.urgency == "high" else 24,
        )

    raw_score = (
        _COMPANY_SIZE_WEIGHTS[extraction.company_size]
        + _INTENT_WEIGHTS[extraction.intent]
        + _URGENCY_WEIGHTS[extraction.urgency]
        + _BUDGET_WEIGHTS[extraction.budget_signal]
    )
    score = max(0, min(100, raw_score))

    if score >= 75:
        return TriageDecision(score=score, route="enterprise_sales", sla_hours=2)
    if score >= 45:
        return TriageDecision(score=score, route="commercial_sdr", sla_hours=8)
    return TriageDecision(score=score, route="self_service", sla_hours=48)
