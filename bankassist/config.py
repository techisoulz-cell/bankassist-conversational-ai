"""Runtime settings, read from environment variables.

Every threshold that changes behaviour lives here so it can be tuned from evals
and reviewed like any other configuration change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value else default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    # LLM provider: "mock" runs fully offline and deterministically; "anthropic" uses Claude.
    llm_provider: str = "mock"
    # Model routing: a small, fast model for intent fallback; a stronger model for grounded answers.
    intent_model: str = "claude-haiku-5-5"
    answer_model: str = "claude-opus-5-5"
    answer_effort: str = "low"

    # NLU thresholds (tuned with evals/run_evals.py)
    nlu_confidence_threshold: float = 0.35
    nlu_ambiguity_margin: float = 0.05
    llm_fallback_min_confidence: float = 0.70

    # RAG thresholds
    rag_top_k: int = 3
    rag_min_relevance: float = 0.12

    # Dialog
    max_fallbacks_before_handoff: int = 2

    # Paths
    intents_path: Path = ROOT / "data" / "intents.json"
    kb_dir: Path = ROOT / "data" / "knowledge_base"
    audit_log_path: Path = ROOT / "logs" / "audit.jsonl"

    # Integrations
    kore_webhook_secret: str | None = None

    # Version of the grounding prompt, recorded in every audit event
    prompt_version: str = "rag-answer-v1"


def load_settings() -> Settings:
    """Build settings from the environment (call once at app start-up)."""
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "mock").lower(),
        intent_model=os.getenv("INTENT_MODEL", "claude-haiku-5-5"),
        answer_model=os.getenv("ANSWER_MODEL", "claude-opus-5-5"),
        answer_effort=os.getenv("ANSWER_EFFORT", "low"),
        nlu_confidence_threshold=_env_float("NLU_CONFIDENCE_THRESHOLD", 0.35),
        nlu_ambiguity_margin=_env_float("NLU_AMBIGUITY_MARGIN", 0.05),
        rag_top_k=_env_int("RAG_TOP_K", 3),
        rag_min_relevance=_env_float("RAG_MIN_RELEVANCE", 0.12),
        max_fallbacks_before_handoff=_env_int("MAX_FALLBACKS_BEFORE_HANDOFF", 2),
        audit_log_path=Path(os.getenv("AUDIT_LOG_PATH", str(ROOT / "logs" / "audit.jsonl"))),
        kore_webhook_secret=os.getenv("KORE_WEBHOOK_SECRET") or None,
    )
