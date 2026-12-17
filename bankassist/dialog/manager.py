"""Deterministic dialog manager for transactional flows.

The LLM never decides whether money moves or a card is blocked. This state
machine does: it fills slots, asks for explicit confirmation, calls the backend
action and handles cancellation. That makes every transactional path
predictable, testable and auditable, which matters for regulated banking flows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from bankassist.actions.core_banking import ActionResult, CoreBankingAPI
from bankassist.dialog.flows import FLOWS, FlowSpec, SlotSpec
from bankassist.dialog.state import ActiveFlow, Session

YES_RE = re.compile(r"^\s*(yes|y|yeah|yep|yup|sure|ok|okay|confirm|proceed|go ahead|do it|please do)\b", re.I)
NO_RE = re.compile(r"^\s*(no|n|nope|nah|don'?t|do not|stop|cancel|wait)\b", re.I)
CANCEL_RE = re.compile(r"^\s*(cancel|stop|never ?mind|forget it|abort|quit)\b", re.I)
BARE_NUMBER_RE = re.compile(r"^\s*\$?\s*(\d[\d,]*(?:\.\d{1,2})?)\s*$")


@dataclass
class DialogTurn:
    text: str
    awaiting_slot: str | None = None
    completed: bool = False
    action: str | None = None
    action_result: ActionResult | None = None
    slots: dict[str, object] = field(default_factory=dict)


class DialogManager:
    def __init__(self, banking: CoreBankingAPI):
        self.banking = banking

    # ---- slot handling -------------------------------------------------
    @staticmethod
    def _slot_value(slot: SlotSpec, text: str, entities: dict, awaited: bool, free_text: bool = True):
        """Find a value for a slot in this turn's entities (or raw text if it's the slot we asked for)."""
        if slot.kind == "account":
            if slot.name in entities:
                return entities[slot.name]
            # A bare "savings" answers whichever account slot we just asked about
            if awaited and "account_type" in entities:
                return entities["account_type"]
            if slot.name == "account_type" and "account_type" in entities:
                return entities["account_type"]
            return None
        if slot.kind == "amount":
            if "amount" in entities:
                return entities["amount"]
            if awaited and (m := BARE_NUMBER_RE.match(text)):
                return float(m.group(1).replace(",", ""))
            return None
        if slot.kind == "merchant":
            if "merchant" in entities:
                return entities["merchant"]
            cleaned = text.strip(" .!?")
            if awaited and free_text and 0 < len(cleaned) <= 40 and not any(ch.isdigit() for ch in cleaned):
                return cleaned.title() if cleaned.islower() else cleaned
            return None
        key = {"card_last4": "card_last4", "date": "date", "count": "count"}[slot.kind]
        return entities.get(key)

    def _fill(self, flow: ActiveFlow, spec: FlowSpec, text: str, entities: dict, free_text: bool = True) -> bool:
        """Fill any slots present in this turn. Returns True if anything was filled."""
        filled = False
        for slot in spec.slots:
            if slot.name in flow.slots:
                continue
            value = self._slot_value(slot, text, entities, awaited=(flow.awaiting == slot.name), free_text=free_text)
            if value is not None:
                flow.slots[slot.name] = value
                filled = True
        return filled

    def _next_step(self, session: Session, flow: ActiveFlow, spec: FlowSpec, customer_id: str) -> DialogTurn:
        for slot in spec.slots:
            if slot.name not in flow.slots:
                if slot.required:
                    flow.awaiting = slot.name
                    return DialogTurn(slot.prompt, awaiting_slot=slot.name, slots=dict(flow.slots))
                flow.slots[slot.name] = slot.default
        flow.awaiting = None
        if spec.confirm_template and not flow.confirming:
            flow.confirming = True
            return DialogTurn(spec.confirm_template.format(**flow.slots), awaiting_slot="confirmation",
                              slots=dict(flow.slots))
        return self._execute(session, flow, spec, customer_id)

    # ---- execution -----------------------------------------------------
    def _execute(self, session: Session, flow: ActiveFlow, spec: FlowSpec, customer_id: str) -> DialogTurn:
        s = flow.slots
        if spec.action == "get_balance":
            result = self.banking.get_balance(customer_id, str(s["account_type"]))
        elif spec.action == "recent_transactions":
            result = self.banking.recent_transactions(customer_id, str(s["account_type"]), int(s["count"]))
        elif spec.action == "block_card":
            result = self.banking.block_card(customer_id, str(s["card_last4"]))
        elif spec.action == "file_dispute":
            result = self.banking.file_dispute(customer_id, float(s["amount"]), str(s["merchant"]), str(s["date"]))
        elif spec.action == "transfer":
            result = self.banking.transfer(customer_id, float(s["amount"]), str(s["from_account"]),
                                           str(s["to_account"]))
        else:  # pragma: no cover - guarded by FLOWS definitions
            raise ValueError(f"Unknown action {spec.action}")
        session.flow_stack.pop()
        return DialogTurn(result.message, completed=True, action=spec.action, action_result=result,
                          slots=dict(s))

    # ---- public API ----------------------------------------------------
    def start(self, session: Session, intent: str, text: str, entities: dict, customer_id: str) -> DialogTurn:
        spec = FLOWS[intent]
        flow = ActiveFlow(intent=intent)
        session.flow_stack.append(flow)
        self._fill(flow, spec, text, entities)
        return self._next_step(session, flow, spec, customer_id)

    def is_cancel(self, text: str) -> bool:
        return bool(CANCEL_RE.match(text))

    def cancel(self, session: Session) -> DialogTurn:
        flow = session.flow_stack.pop()
        return DialogTurn(f"Okay, I've cancelled {FLOWS[flow.intent].description}. Anything else I can help with?",
                          completed=True)

    def try_continue(self, session: Session, text: str, entities: dict, customer_id: str,
                     free_text: bool = True) -> DialogTurn | None:
        """Continue the active flow if this turn answers it. Returns None if the turn is about something else.

        ``free_text=False`` only accepts structured answers (entities, yes/no), so the caller can first
        check whether the user switched topic before accepting raw text as, say, a merchant name.
        """
        flow = session.active_flow
        assert flow is not None
        spec = FLOWS[flow.intent]
        if flow.confirming:
            if YES_RE.match(text):
                return self._execute(session, flow, spec, customer_id)
            if NO_RE.match(text):
                return self.cancel(session)
            return None
        if self._fill(flow, spec, text, entities, free_text=free_text):
            return self._next_step(session, flow, spec, customer_id)
        return None

    def reprompt(self, session: Session) -> str:
        """Text to bring the user back to a suspended flow after a context switch."""
        flow = session.active_flow
        if flow is None:
            return ""
        spec = FLOWS[flow.intent]
        if flow.confirming:
            question = spec.confirm_template.format(**flow.slots) if spec.confirm_template else ""
        else:
            question = next((s.prompt for s in spec.slots if s.name == flow.awaiting), "")
        return f"Back to {spec.description}: {question}"
