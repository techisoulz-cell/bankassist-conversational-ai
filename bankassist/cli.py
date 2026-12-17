"""Interactive terminal demo.

    uv run python -m bankassist.cli                 # signed-in customer CUST-1001
    uv run python -m bankassist.cli --anonymous     # not signed in
    uv run python -m bankassist.cli --employee      # agent / employee entitlements
"""

from __future__ import annotations

import argparse
import uuid

from bankassist.audit.logger import AuditLogger
from bankassist.config import load_settings
from bankassist.llm.router import build_provider
from bankassist.orchestrator import Orchestrator
from bankassist.schemas import ChatRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="BankAssist terminal demo")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--anonymous", action="store_true")
    group.add_argument("--employee", action="store_true")
    parser.add_argument("--debug", action="store_true", help="show intent, confidence, route and sources")
    args = parser.parse_args()

    settings = load_settings()
    orchestrator = Orchestrator(settings, build_provider(settings), AuditLogger(settings.audit_log_path))
    role = "anonymous" if args.anonymous else "employee" if args.employee else "customer"
    customer_id = None if args.anonymous else "EMP-0001" if args.employee else "CUST-1001"
    session_id = uuid.uuid4().hex[:12]
    print(f"BankAssist demo ({role}, provider={settings.llm_provider}). Type 'quit' to exit.\n")

    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"quit", "exit"}:
            break
        if not message:
            continue
        reply = orchestrator.handle(ChatRequest(session_id=session_id, message=message[:2000],
                                                customer_id=customer_id, role=role, channel="cli"))
        print(f"Bot: {reply.text}")
        if args.debug:
            print(f"     [route={reply.route} intent={reply.intent} conf={reply.confidence} "
                  f"src={reply.intent_source} sources={[s.doc_id for s in reply.sources]} "
                  f"handoff={reply.handoff.queue if reply.handoff else None} flags={reply.guardrail_flags}]")
        print()


if __name__ == "__main__":
    main()
