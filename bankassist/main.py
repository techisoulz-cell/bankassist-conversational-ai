"""FastAPI application.

Run locally:  uv run uvicorn bankassist.main:app --reload
API docs:     http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from bankassist import __version__
from bankassist.audit.logger import AuditLogger
from bankassist.config import Settings, load_settings
from bankassist.guardrails.pii import mask_pii
from bankassist.integrations.kore import router as kore_router
from bankassist.llm.router import build_provider
from bankassist.orchestrator import Orchestrator
from bankassist.schemas import ChatRequest, ChatResponse, RAGRequest, RAGResponse

log = logging.getLogger("bankassist")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(
        title="BankAssist",
        version=__version__,
        description="Hybrid NLU + GenAI virtual assistant for card servicing.",
    )
    app.state.settings = settings
    app.state.orchestrator = Orchestrator(settings, build_provider(settings), AuditLogger(settings.audit_log_path))

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        # Log details server-side; never leak internals to the client.
        log.exception("Unhandled error: %s", type(exc).__name__)
        return JSONResponse(status_code=500, content={"error": "Internal server error"})

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "llm_provider": settings.llm_provider}

    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        return app.state.orchestrator.handle(req)

    @app.post("/v1/rag/answer", response_model=RAGResponse)
    def rag_answer(req: RAGRequest) -> RAGResponse:
        """Knowledge-only endpoint, e.g. for a platform that does its own NLU and only needs grounded answers."""
        orch: Orchestrator = app.state.orchestrator
        masked, _ = mask_pii(req.question)
        result = orch.rag.answer(masked, req.role)
        return RAGResponse(text=result.text, abstained=result.abstained, sources=orch.sources_for(result),
                           reason=result.reason)

    app.include_router(kore_router)
    return app


app = create_app()
