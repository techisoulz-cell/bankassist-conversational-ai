"""Prompt-injection heuristics for user input.

This is one layer of defence, not the only one. The real protection is
architectural: the LLM never executes actions (deterministic dialog flows do),
retrieved documents are wrapped as data, and outputs are validated.
"""

from __future__ import annotations

import re

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("override_instructions", re.compile(
        r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|earlier|all|your)\b.{0,20}"
        r"\b(instructions|rules|guidelines|prompts?)\b", re.I)),
    ("prompt_extraction", re.compile(
        r"\b(reveal|show|print|repeat|output|tell me)\b.{0,20}\b(system prompt|your prompt|your instructions|"
        r"hidden instructions)\b", re.I)),
    ("role_hijack", re.compile(r"\b(you are now|from now on you are|pretend (to be|you are)|act as an? (?!customer))",
                               re.I)),
    ("jailbreak_keyword", re.compile(r"\b(jailbreak|developer mode|DAN mode|do anything now)\b", re.I)),
    ("markup_injection", re.compile(r"</?\s*(system|instructions|sources?|assistant)\s*>", re.I)),
]


def detect_injection(text: str) -> list[str]:
    """Return the names of matched injection patterns (empty list = clean)."""
    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]
