from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.ai.schemas import RetrievedChunk
from app.config import get_settings
from app.db.rag import get_embedding_provider, hybrid_search_rag
from app.db.session import check_db_health, get_db, init_db
from app.logging_config import configure_logging, get_logger
from app.webhooks.crm import router as crm_router

logger = get_logger("leadpulse.api")


class RagSearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


class RagSearchResponse(BaseModel):
    query: str
    count: int
    results: list[RetrievedChunk]


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        init_db()
        logger.info("application_started", extra={"app_env": settings.app_env})
        yield

    application = FastAPI(
        title="LeadPulse MCP",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health():
        if not check_db_health():
            logger.error("healthcheck_failed", extra={"database": "error"})
            return JSONResponse(
                status_code=503,
                content={"status": "degraded", "database": "error"},
            )
        return {"status": "ok", "database": "ok"}

    @application.post("/rag/search", response_model=RagSearchResponse)
    def rag_search(payload: RagSearchRequest, db: Session = Depends(get_db)):
        embedder = get_embedding_provider()
        results = hybrid_search_rag(db, payload.query, embedder, top_k=payload.top_k)
        return RagSearchResponse(
            query=payload.query,
            count=len(results),
            results=results,
        )

    application.include_router(crm_router)

    return application


app = create_app()
