"""API request and response models (validated by Pydantic)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["anonymous", "customer", "employee"]


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)
    # Identity is asserted by the authenticated channel (web/app session, Kore.ai channel context).
    # See docs/SECURITY_AND_COMPLIANCE.md: in production this comes from a verified token, not the body.
    customer_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    role: Role = "anonymous"
    channel: str = Field(default="web", max_length=32)


class Source(BaseModel):
    doc_id: str
    title: str
    section: str
    version: str
    effective_date: str


class Handoff(BaseModel):
    queue: str
    reason: str
    summary: str


class ChatResponse(BaseModel):
    trace_id: str
    text: str
    route: str
    intent: str | None = None
    confidence: float | None = None
    intent_source: str | None = None
    awaiting_slot: str | None = None
    sources: list[Source] = Field(default_factory=list)
    handoff: Handoff | None = None
    guardrail_flags: list[str] = Field(default_factory=list)


class RAGRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    role: Role = "anonymous"


class RAGResponse(BaseModel):
    text: str
    abstained: bool
    sources: list[Source] = Field(default_factory=list)
    reason: str | None = None
