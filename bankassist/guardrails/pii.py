"""PII masking.

Runs on every user message BEFORE anything else (NLU, LLM, logs). Masked tokens keep
the last four digits (e.g. ``[CARD_****1111]``) so the assistant can still say
"the card ending 1111" and the entity extractor can still fill the card slot,
but the full number never reaches a model, a log file or an audit record.
"""

from __future__ import annotations

import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
AADHAAR_RE = re.compile(r"(?<!\d)\d{4} \d{4} \d{4}(?![\d ]*\d)")
PHONE_RES = [
    re.compile(r"\+\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}"),
    re.compile(r"\(\d{3}\)\s?\d{3}-\d{4}"),
    re.compile(r"(?<!\d)\d{3}-\d{3}-\d{4}(?!\d)"),
]
# 13-19 digits, optionally separated by single spaces or dashes
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
MOBILE_IN_RE = re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)")
ACCOUNT_RE = re.compile(r"(?<![\d*])\d{9,18}(?!\d)")


def luhn_valid(digits: str) -> bool:
    """Luhn checksum used by payment card numbers."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Return (masked_text, flags). Flags look like ``pii:card`` for auditing."""
    flags: list[str] = []

    def sub(pattern: re.Pattern[str], label: str, replacement, value: str) -> str:
        new_value, count = pattern.subn(replacement, value)
        if count:
            flags.append(f"pii:{label}")
        return new_value

    text = sub(EMAIL_RE, "email", "[EMAIL]", text)
    text = sub(SSN_RE, "ssn", "[SSN]", text)

    def card_replacement(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            if "pii:card" not in flags:
                flags.append("pii:card")
            return f"[CARD_****{digits[-4:]}]"
        return match.group(0)  # not a card; the account pass below may still mask it

    # Cards first (Luhn-validated), so a 16-digit card is never mistaken for a 12-digit national ID.
    text = CARD_RE.sub(card_replacement, text)
    text = sub(AADHAAR_RE, "national_id", "[NATIONAL_ID]", text)
    for phone_re in PHONE_RES:
        text = sub(phone_re, "phone", "[PHONE]", text)
    text = sub(MOBILE_IN_RE, "phone", "[PHONE]", text)
    text = sub(ACCOUNT_RE, "account", lambda m: f"[ACCOUNT_****{m.group(0)[-4:]}]", text)
    return text, flags
