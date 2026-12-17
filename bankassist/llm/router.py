"""Choose the LLM provider from configuration."""

from __future__ import annotations

from bankassist.config import Settings
from bankassist.llm.base import LLMProvider
from bankassist.llm.mock_provider import MockProvider


def build_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "anthropic":
        from bankassist.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(settings)
    return MockProvider()
