"""Conversation state.

In-memory for the demo. In production this would live in Redis (or the
conversational platform's session store) with a TTL, so any API instance can
serve any turn and sessions expire automatically.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

MAX_HISTORY = 20


@dataclass
class ActiveFlow:
    intent: str
    slots: dict[str, object] = field(default_factory=dict)
    awaiting: str | None = None
    confirming: bool = False


@dataclass
class Session:
    session_id: str
    history: list[tuple[str, str]] = field(default_factory=list)   # (speaker, masked text)
    flow_stack: list[ActiveFlow] = field(default_factory=list)      # supports context switching
    fallback_count: int = 0
    handed_off: bool = False

    @property
    def active_flow(self) -> ActiveFlow | None:
        return self.flow_stack[-1] if self.flow_stack else None

    def add(self, speaker: str, text: str) -> None:
        self.history.append((speaker, text))
        del self.history[:-MAX_HISTORY]


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> Session:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = Session(session_id)
            return self._sessions[session_id]
