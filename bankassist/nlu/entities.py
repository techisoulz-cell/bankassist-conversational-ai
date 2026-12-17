"""Rule-based entity extraction.

Banking entities (amounts, card digits, account types, dates) have predictable
formats, so regular expressions are more precise, auditable and cheaper than an
ML or LLM extractor. Extraction runs on PII-masked text: a full card number has
already become ``[CARD_****1234]``, and we read the last four digits from that token.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

AMOUNT_RES = [
    re.compile(r"(?:\$|usd\s?|₹|rs\.?\s?|inr\s?)(\d[\d,]*(?:\.\d{1,2})?)", re.I),
    re.compile(r"(\d[\d,]*(?:\.\d{1,2})?)\s?(?:dollars|usd|rupees|inr|bucks)\b", re.I),
]
CARD_TOKEN_RE = re.compile(r"\[CARD_\*{4}(\d{4})\]")
CARD_LAST4_RE = re.compile(
    r"\b(?:card|ending(?: in)?|ends with|last (?:4|four)(?: digits)?(?: are| is)?)\D{0,12}?(\d{4})\b", re.I
)
BARE_LAST4_RE = re.compile(r"^\s*(\d{4})\s*$")
ACCOUNT_TYPE_RE = re.compile(r"\b(savings|saving|checking|current)\b", re.I)
FROM_ACCOUNT_RE = re.compile(r"\bfrom (?:my )?(savings|saving|checking|current)\b", re.I)
TO_ACCOUNT_RE = re.compile(r"\b(?:to|into) (?:my )?(savings|saving|checking|current)\b", re.I)
COUNT_RE = re.compile(r"\b(?:last|latest|recent)\s+(\d{1,2})\b", re.I)
ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")
RELATIVE_DATE_RE = re.compile(r"\b(today|yesterday|day before yesterday)\b", re.I)
MERCHANT_RE = re.compile(r"\b(?:at|from|on)\s+([A-Z][\w&'.-]*(?:\s+[A-Z][\w&'.-]*){0,3})")

_ACCOUNT_NORMALISE = {"saving": "savings", "savings": "savings", "checking": "checking", "current": "checking"}
_NOT_MERCHANTS = {"I", "My", "The", "Savings", "Checking", "Current", "Monday", "Tuesday", "Wednesday",
                  "Thursday", "Friday", "Saturday", "Sunday"}


def _normalise_account(value: str) -> str:
    return _ACCOUNT_NORMALISE[value.lower()]


def _parse_date(text: str, today: date) -> str | None:
    if m := RELATIVE_DATE_RE.search(text):
        word = m.group(1).lower()
        offset = {"today": 0, "yesterday": 1, "day before yesterday": 2}[word]
        return (today - timedelta(days=offset)).isoformat()
    if m := ISO_DATE_RE.search(text):
        return m.group(1)
    if m := SLASH_DATE_RE.search(text):
        month, day, year = int(m.group(1)), int(m.group(2)), m.group(3)
        yr = int(year) if year else today.year
        if yr < 100:
            yr += 2000
        try:
            return date(yr, month, day).isoformat()
        except ValueError:
            return None
    return None


def extract_entities(text: str, today: date | None = None) -> dict[str, str | float | int]:
    """Extract banking entities from (already PII-masked) text."""
    today = today or date.today()
    entities: dict[str, str | float | int] = {}

    for amount_re in AMOUNT_RES:
        if m := amount_re.search(text):
            entities["amount"] = float(m.group(1).replace(",", ""))
            break

    if m := CARD_TOKEN_RE.search(text):
        entities["card_last4"] = m.group(1)
    elif m := CARD_LAST4_RE.search(text):
        entities["card_last4"] = m.group(1)
    elif m := BARE_LAST4_RE.match(text):
        entities["card_last4"] = m.group(1)

    if m := FROM_ACCOUNT_RE.search(text):
        entities["from_account"] = _normalise_account(m.group(1))
    if m := TO_ACCOUNT_RE.search(text):
        entities["to_account"] = _normalise_account(m.group(1))
    if m := ACCOUNT_TYPE_RE.search(text):
        entities["account_type"] = _normalise_account(m.group(1))

    if m := COUNT_RE.search(text):
        entities["count"] = int(m.group(1))

    if parsed := _parse_date(text, today):
        entities["date"] = parsed

    for m in MERCHANT_RE.finditer(text):
        candidate = m.group(1).strip(" .")
        if candidate.split()[0] not in _NOT_MERCHANTS:
            entities["merchant"] = candidate
            break

    return entities
