"""Mock core-banking API.

In production these would be calls to the bank's card-management and core
systems through an API gateway. The key design point holds either way: every
action re-checks entitlements and business rules HERE, in code, regardless of
what the conversation layer or any LLM decided.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import date


@dataclass
class ActionResult:
    ok: bool
    message: str
    data: dict = field(default_factory=dict)


DAILY_TRANSFER_LIMIT = 10_000.00
DISPUTE_SPECIALIST_THRESHOLD = 5_000.00


class CoreBankingAPI:
    def __init__(self) -> None:
        self._case_ids = itertools.count(1)
        self.accounts: dict[str, dict[str, float]] = {
            "CUST-1001": {"savings": 15_234.50, "checking": 2_045.00},
            "CUST-1002": {"savings": 820.00, "checking": 310.25},
        }
        self.cards: dict[str, dict[str, str]] = {
            "CUST-1001": {"4821": "active", "1111": "active"},
            "CUST-1002": {"7310": "active"},
        }
        self.transactions: dict[str, dict[str, list[dict]]] = {
            "CUST-1001": {
                "checking": [
                    {"date": "2026-12-15", "merchant": "Amazon", "amount": -45.99},
                    {"date": "2026-12-14", "merchant": "Uber", "amount": -18.40},
                    {"date": "2026-12-13", "merchant": "Salary", "amount": 4_200.00},
                    {"date": "2026-12-12", "merchant": "Whole Foods", "amount": -82.17},
                    {"date": "2026-12-10", "merchant": "Netflix", "amount": -15.49},
                    {"date": "2026-12-09", "merchant": "Shell", "amount": -52.30},
                ],
                "savings": [{"date": "2026-12-01", "merchant": "Interest", "amount": 12.71}],
            },
            "CUST-1002": {"checking": [{"date": "2026-12-11", "merchant": "Target", "amount": -64.00}],
                          "savings": []},
        }

    def _known(self, customer_id: str) -> bool:
        return customer_id in self.accounts

    def get_balance(self, customer_id: str, account_type: str) -> ActionResult:
        if not self._known(customer_id) or account_type not in self.accounts[customer_id]:
            return ActionResult(False, f"I couldn't find a {account_type} account on your profile.")
        balance = self.accounts[customer_id][account_type]
        return ActionResult(True, f"Your {account_type} balance is ${balance:,.2f}.", {"balance": balance})

    def recent_transactions(self, customer_id: str, account_type: str, count: int = 5) -> ActionResult:
        count = max(1, min(int(count), 20))
        txns = self.transactions.get(customer_id, {}).get(account_type)
        if txns is None:
            return ActionResult(False, f"I couldn't find a {account_type} account on your profile.")
        if not txns:
            return ActionResult(True, f"There are no recent transactions on your {account_type} account.")
        lines = [f"{t['date']}  {t['merchant']}  {'-' if t['amount'] < 0 else '+'}${abs(t['amount']):,.2f}"
                 for t in txns[:count]]
        return ActionResult(True, f"Your last {len(lines)} {account_type} transactions:\n" + "\n".join(lines),
                            {"transactions": txns[:count]})

    def block_card(self, customer_id: str, card_last4: str) -> ActionResult:
        status = self.cards.get(customer_id, {}).get(card_last4)
        if status is None:  # entitlement check: the card must belong to this customer
            return ActionResult(False, f"I couldn't find a card ending {card_last4} on your profile.")
        if status == "blocked":
            return ActionResult(True, f"The card ending {card_last4} is already blocked.")
        self.cards[customer_id][card_last4] = "blocked"
        return ActionResult(True, f"Done. The card ending {card_last4} is now blocked. "
                                  "A replacement will arrive in 5 to 7 business days.",
                            {"card_last4": card_last4, "status": "blocked"})

    def file_dispute(self, customer_id: str, amount: float, merchant: str, txn_date: str) -> ActionResult:
        if not self._known(customer_id):
            return ActionResult(False, "I couldn't find your profile.")
        if amount <= 0:
            return ActionResult(False, "The disputed amount must be greater than zero.")
        case_id = f"DSP-{date.today():%Y%m%d}-{next(self._case_ids):04d}"
        specialist = amount > DISPUTE_SPECIALIST_THRESHOLD
        message = (f"Your dispute for ${amount:,.2f} at {merchant} on {txn_date} has been filed. "
                   f"Case reference: {case_id}.")
        message += (" Because of the amount, a disputes specialist will review it and contact you."
                    if specialist else
                    " If eligible, a provisional credit will be applied within 10 business days.")
        return ActionResult(True, message, {"case_id": case_id, "specialist_review": specialist})

    def transfer(self, customer_id: str, amount: float, from_account: str, to_account: str) -> ActionResult:
        accounts = self.accounts.get(customer_id)
        if not accounts or from_account not in accounts or to_account not in accounts:
            return ActionResult(False, "I couldn't find one of those accounts on your profile.")
        if from_account == to_account:
            return ActionResult(False, "The source and destination accounts must be different.")
        if amount <= 0:
            return ActionResult(False, "The transfer amount must be greater than zero.")
        if amount > DAILY_TRANSFER_LIMIT:
            return ActionResult(False, f"That's above the daily chat transfer limit of ${DAILY_TRANSFER_LIMIT:,.0f}. "
                                       "Please use online banking for larger transfers.")
        if accounts[from_account] < amount:
            return ActionResult(False, f"Your {from_account} account doesn't have enough funds for that transfer.")
        accounts[from_account] -= amount
        accounts[to_account] += amount
        return ActionResult(True, f"Done. ${amount:,.2f} moved from {from_account} to {to_account}. "
                                  f"New {from_account} balance: ${accounts[from_account]:,.2f}.")
