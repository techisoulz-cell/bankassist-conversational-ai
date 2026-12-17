"""Business-policy guardrails: things a bank's virtual assistant must not do."""

from __future__ import annotations

import re

from bankassist.guardrails.pii import mask_pii

ADVICE_PATTERNS = [
    re.compile(r"\bshould i (invest|buy|sell|put my money)\b", re.I),
    re.compile(r"\b(which|what) (stocks?|shares|crypto|bonds?|funds?|mutual funds?|etfs?)\b"
               r".{0,20}\b(buy|invest|should)\b", re.I),
    re.compile(r"\b(investment|financial|tax) advice\b", re.I),
    re.compile(r"\b(best|good|safest) (stocks?|investments?|funds?|crypto)\b", re.I),
    re.compile(r"\bshould i (take|get) (a |an )?(loan|mortgage|personal loan)\b", re.I),
]

ADVICE_RESPONSE = (
    "I'm not able to give investment, tax or credit advice. "
    "A licensed Northwind advisor can help with that. Would you like me to connect you?"
)

GUARDRAIL_BLOCK_RESPONSE = (
    "I can only help with Northwind Bank account and card questions. "
    "Try asking about your balance, recent transactions, blocking a card, disputes or card fees."
)


def is_financial_advice_request(text: str) -> bool:
    return any(p.search(text) for p in ADVICE_PATTERNS)


def check_output(text: str) -> tuple[str, list[str]]:
    """Final safety net on every response: re-mask any PII that slipped through."""
    safe_text, flags = mask_pii(text)
    return safe_text, [f"output_{f}" for f in flags]
