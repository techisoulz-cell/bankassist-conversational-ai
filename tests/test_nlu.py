from datetime import date

import pytest

from bankassist.config import Settings
from bankassist.nlu.classifier import IntentCatalog, IntentClassifier
from bankassist.nlu.entities import extract_entities


@pytest.fixture(scope="module")
def classifier():
    return IntentClassifier(IntentCatalog.from_file(Settings().intents_path).examples)


@pytest.mark.parametrize("text,intent", [
    ("my debit card was stolen", "block_card"),
    ("how much is in my checking account", "check_balance"),
    ("I don't recognise a charge from Netflix", "dispute_transaction"),
    ("move 200 dollars to savings", "transfer_funds"),
    ("what is the fee for using my card abroad", "product_question"),
    ("connect me with a person", "agent_handoff"),
])
def test_classifies_common_intents(classifier, text, intent):
    assert classifier.predict(text).intent == intent


def test_typo_robustness(classifier):
    assert classifier.predict("blok my crad").intent == "block_card"


def test_entities_amount_merchant_date():
    e = extract_entities("dispute $120.50 at Best Buy yesterday", today=date(2026, 12, 18))
    assert e["amount"] == 120.50
    assert e["merchant"] == "Best Buy"
    assert e["date"] == "2026-12-17"


def test_entities_card_from_masked_token_and_phrase():
    assert extract_entities("block [CARD_****1111]")["card_last4"] == "1111"
    assert extract_entities("the card ending in 4821")["card_last4"] == "4821"


def test_entities_transfer_accounts():
    e = extract_entities("move $500 from savings to checking")
    assert (e["amount"], e["from_account"], e["to_account"]) == (500.0, "savings", "checking")


def test_entities_slash_date():
    assert extract_entities("it was on 12/14", today=date(2026, 12, 18))["date"] == "2026-12-14"
