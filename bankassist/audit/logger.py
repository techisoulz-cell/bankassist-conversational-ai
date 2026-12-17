"""Append-only audit trail (JSON Lines).

Every turn records what the assistant understood, which route it took, which
sources it used, which model and prompt version produced the answer, token
usage, and every guardrail that fired. Only PII-masked text is ever written.
This supports explainability, incident review and model-risk monitoring.
In production, ship these events to the bank's log platform (Splunk / ELK)
with retention set by policy.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path


class AuditLogger:
    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: dict) -> None:
        record = {"ts": datetime.now(UTC).isoformat(), **event}
        if self.path is None:
            return
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
