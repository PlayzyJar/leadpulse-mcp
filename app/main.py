from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db.session import check_db_health, init_db
from app.logging_config import configure_logging, get_logger
from app.webhooks.crm import router as crm_router

logger = get_logger("leadpulse.api")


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

    application.include_router(crm_router)

    return application


app = create_app()
