"""Deterministic offline provider.

Honours the same contract as the real provider (answer only from <source> blocks,
cite ids in [brackets], reply INSUFFICIENT_CONTEXT otherwise) using extractive
sentence selection. This lets the full system, tests and evals run in CI with no
API key, no cost and fully reproducible results.
"""

from __future__ import annotations

import re

from bankassist.llm.base import IntentGuess, LLMResult

SOURCE_RE = re.compile(r'<source id="([^"]+)"[^>]*>(.*?)</source>', re.S)
QUESTION_RE = re.compile(r"<question>\s*(.*?)\s*</question>", re.S)
WORD_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "do", "does", "i", "my", "me", "you", "your", "what", "how", "can", "to",
    "of", "for", "on", "in", "it", "if", "and", "or", "be", "will", "there", "this", "that", "with", "when",
    "get", "have", "has", "any", "we", "our", "us", "at", "by", "about", "long", "much",
}


def _terms(text: str) -> set[str]:
    # Crude stemming (first 5 letters) so "escalation" matches "escalated", "disputes" matches "dispute".
    return {w[:5] for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS and len(w) > 1}


class MockProvider:
    name = "mock"

    def complete(self, *, system: str, user: str) -> LLMResult:
        question_match = QUESTION_RE.search(user)
        question_terms = _terms(question_match.group(1) if question_match else user)
        best: tuple[int, str, str] | None = None
        for doc_id, body in SOURCE_RE.findall(user):
            for sentence in re.split(r"(?<=[.!?])\s+", body.strip()):
                overlap = len(question_terms & _terms(sentence))
                if overlap and (best is None or overlap > best[0]):
                    best = (overlap, sentence.strip(), doc_id)
        if best is None or best[0] < 2:
            return LLMResult(text="INSUFFICIENT_CONTEXT", model="mock-extractive")
        _, sentence, doc_id = best
        return LLMResult(text=f"{sentence} [{doc_id}]", model="mock-extractive")

    def classify_intent(self, *, text: str, intents: dict[str, str]) -> IntentGuess | None:
        return None  # no zero-shot fallback offline; the ML classifier result stands
