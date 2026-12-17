"""Declarative definitions of transactional flows.

Each flow lists the slots it needs, whether the user must be authenticated, an
optional confirmation message, and the backend action to call. This is the same
idea as a Dialog Task in platforms like Kore.ai XO: Entity nodes collect slots, a
Confirmation node asks before acting, and a Service node calls the backend.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SlotSpec:
    name: str
    prompt: str
    kind: str                     # amount | card_last4 | account | date | merchant | count
    required: bool = True
    default: object | None = None


@dataclass(frozen=True)
class FlowSpec:
    intent: str
    description: str
    slots: tuple[SlotSpec, ...]
    action: str
    requires_auth: bool = True
    confirm_template: str | None = None
    handoff_queue: str = "general"


FLOWS: dict[str, FlowSpec] = {
    "check_balance": FlowSpec(
        intent="check_balance",
        description="checking your balance",
        slots=(SlotSpec("account_type", "Which account: savings or checking?", "account"),),
        action="get_balance",
    ),
    "recent_transactions": FlowSpec(
        intent="recent_transactions",
        description="showing your recent transactions",
        slots=(
            SlotSpec("account_type", "Which account: savings or checking?", "account"),
            SlotSpec("count", "", "count", required=False, default=5),
        ),
        action="recent_transactions",
    ),
    "block_card": FlowSpec(
        intent="block_card",
        description="blocking your card",
        slots=(SlotSpec("card_last4", "For security, what are the last 4 digits of the card you want to block?",
                        "card_last4"),),
        action="block_card",
        confirm_template=("I'll block the card ending {card_last4} right away. A blocked card can't be "
                          "unblocked, and a replacement will be issued. Shall I go ahead? (yes/no)"),
        handoff_queue="card_services",
    ),
    "dispute_transaction": FlowSpec(
        intent="dispute_transaction",
        description="disputing a transaction",
        slots=(
            SlotSpec("amount", "What was the amount of the charge you want to dispute?", "amount"),
            SlotSpec("merchant", "Which merchant was the charge from?", "merchant"),
            SlotSpec("date", "When did the charge happen? (for example: yesterday, or 12/14)", "date"),
        ),
        action="file_dispute",
        confirm_template=("To confirm: you want to dispute ${amount:,.2f} at {merchant} on {date}. "
                          "Shall I file the dispute? (yes/no)"),
        handoff_queue="disputes",
    ),
    "transfer_funds": FlowSpec(
        intent="transfer_funds",
        description="transferring money",
        slots=(
            SlotSpec("amount", "How much would you like to transfer?", "amount"),
            SlotSpec("from_account", "Which account should the money come from: savings or checking?", "account"),
            SlotSpec("to_account", "Which account should it go to: savings or checking?", "account"),
        ),
        action="transfer",
        confirm_template=("To confirm: transfer ${amount:,.2f} from {from_account} to {to_account}. "
                          "Shall I proceed? (yes/no)"),
        handoff_queue="payments",
    ),
}
