"""Webhook adapter so a conversational platform such as Kore.ai XO can call BankAssist.

Typical setup (see docs/KORE_AI_INTEGRATION.md):
  * A Kore.ai Dialog Task uses a Service node (REST call) to POST the user's
    message and session details to /integrations/kore/webhook.
  * BankAssist returns the reply text plus structured fields (intent, sources,
    handoff) that the Dialog Task can branch on, for example routing to an
    Agent Transfer node when ``handoff`` is true.

The payload shape below is this project's own contract, which you map to the
platform's context variables when configuring the Service node. Calls are
authenticated with a shared secret header, compared in constant time.
"""

from __future__ import annotations

import hmac

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field

from bankassist.schemas import ChatRequest, Role


class KoreWebhookRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)
    user_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    role: Role = "customer"
    channel: str = Field(default="kore", max_length=32)


class KoreWebhookResponse(BaseModel):
    text: str
    intent: str | None
    confidence: float | None
    route: str
    awaiting_slot: str | None
    handoff: bool
    handoff_queue: str | None
    handoff_summary: str | None
    sources: list[str]
    trace_id: str


router = APIRouter(prefix="/integrations/kore", tags=["integrations"])


@router.post("/webhook", response_model=KoreWebhookResponse)
def kore_webhook(payload: KoreWebhookRequest, request: Request,
                 x_webhook_secret: str | None = Header(default=None)) -> KoreWebhookResponse:
    settings = request.app.state.settings
    if not settings.kore_webhook_secret:
        raise HTTPException(status_code=503, detail="Webhook integration is not configured")
    if not x_webhook_secret or not hmac.compare_digest(x_webhook_secret, settings.kore_webhook_secret):
        raise HTTPException(status_code=401, detail="Invalid webhook secret")

    reply = request.app.state.orchestrator.handle(ChatRequest(
        session_id=payload.session_id,
        message=payload.message,
        customer_id=payload.user_id,
        role=payload.role if payload.user_id else "anonymous",
        channel=payload.channel,
    ))
    return KoreWebhookResponse(
        text=reply.text,
        intent=reply.intent,
        confidence=reply.confidence,
        route=reply.route,
        awaiting_slot=reply.awaiting_slot,
        handoff=reply.handoff is not None,
        handoff_queue=reply.handoff.queue if reply.handoff else None,
        handoff_summary=reply.handoff.summary if reply.handoff else None,
        sources=[s.doc_id for s in reply.sources],
        trace_id=reply.trace_id,
    )
