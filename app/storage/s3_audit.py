import json
from pathlib import Path
from typing import Any

import boto3

from app.logging_config import get_logger

logger = get_logger("leadpulse.audit")


class AuditStorage:
    """Persist webhook audit records to S3 with automatic local directory fallback."""

    def __init__(self, bucket: str, region: str = "us-east-1", local_dir: str = ".local_s3"):
        self.bucket = bucket.strip()
        self.region = region
        self.local_dir = Path(local_dir)

    def write_json(self, key: str, payload: dict[str, Any]) -> str:
        """Write JSON audit payload to S3 when configured, otherwise to local_dir."""
        serialized = json.dumps(payload, default=str, ensure_ascii=False, indent=2).encode("utf-8")
        if self.bucket:
            try:
                client = boto3.client("s3", region_name=self.region)
                client.put_object(
                    Bucket=self.bucket,
                    Key=key,
                    Body=serialized,
                    ContentType="application/json",
                )
                return f"s3://{self.bucket}/{key}"
            except Exception as exc:
                logger.warning(
                    "s3_audit_write_failed_using_local_fallback",
                    extra={"key": key, "bucket": self.bucket, "error": str(exc)},
                )

        local_root = self.local_dir.resolve()
        target = (local_root / key).resolve()
        if target == local_root or not target.is_relative_to(local_root):
            raise ValueError("Invalid audit key path")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(serialized)
        return str(target)
