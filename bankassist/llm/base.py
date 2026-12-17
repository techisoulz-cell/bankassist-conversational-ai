"""Provider-neutral LLM interface.

The rest of the app depends only on this interface, never on a vendor SDK, so
providers can be swapped (Claude direct, Claude on Bedrock/Vertex inside the
bank's cloud, or an internally hosted model) without touching business logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field


class LLMUnavailable(Exception):
    """Raised when the provider fails (outage, rate limit, timeout). Callers degrade gracefully."""


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class IntentGuess(BaseModel):
    intent: str
    confidence: float = Field(ge=0.0, le=1.0)


class LLMProvider(Protocol):
    name: str

    def complete(self, *, system: str, user: str) -> LLMResult:
        """Generate a grounded answer."""
        ...

    def classify_intent(self, *, text: str, intents: dict[str, str]) -> IntentGuess | None:
        """Zero-shot intent classification; return None if not supported or unsure."""
        ...
