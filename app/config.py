from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "local"
    log_level: str = "INFO"
    database_url: str = "postgresql+psycopg://leadpulse:leadpulse@db:5432/leadpulse"
    webhook_secret: str = "dev-webhook-secret-change-me"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_provider: Literal["deterministic", "gemini"] = "deterministic"
    llm_provider: Literal["fallback", "gemini"] = "fallback"

    aws_region: str = "us-east-1"
    aws_s3_bucket: str = ""
    local_audit_dir: str = ".local_s3"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
