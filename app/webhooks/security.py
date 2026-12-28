import hashlib
import hmac


def compute_hmac_signature(raw_body: bytes, secret: str) -> str:
    """Compute a sha256=<hex> HMAC signature for a raw webhook payload."""
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_hmac_signature(raw_body: bytes, signature: str | None, secret: str) -> bool:
    """Verify X-LeadPulse-Signature in constant time using hmac.compare_digest."""
    if not signature or not secret:
        return False
    expected = compute_hmac_signature(raw_body, secret)
    return hmac.compare_digest(
        expected.encode("utf-8"),
        signature.strip().encode("utf-8"),
    )
