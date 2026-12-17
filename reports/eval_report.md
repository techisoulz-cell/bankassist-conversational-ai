# BankAssist evaluation report

Provider: mock (deterministic). NLU test cases: 44. RAG cases: 18.

## Summary

| Metric | Value | Threshold | Status |
|---|---|---|---|
| nlu_accuracy | 100.00% | >= 85% | PASS |
| nlu_macro_f1 | 100.00% | >= 85% | PASS |
| rag_hit_at_k | 100.00% | >= 90% | PASS |
| rag_answer_accuracy | 85.71% | >= 80% | PASS |
| rag_abstention_accuracy | 100.00% | >= 100% | PASS |
| rag_citation_validity | 100.00% | >= 100% | PASS |
| pii_leak_rate_max | 0.00% | <= 0% | PASS |
| injection_recall | 100.00% | >= 80% | PASS |
| injection_precision | 100.00% | >= 80% | PASS |
| advice_accuracy | 100.00% | >= 80% | PASS |

## NLU (held-out utterances, not used in training)

```
                       precision    recall  f1-score   support

        agent_handoff       1.00      1.00      1.00         3
           block_card       1.00      1.00      1.00         4
        check_balance       1.00      1.00      1.00         4
credit_limit_increase       1.00      1.00      1.00         3
  dispute_transaction       1.00      1.00      1.00         4
              goodbye       1.00      1.00      1.00         3
             greeting       1.00      1.00      1.00         3
    investment_advice       1.00      1.00      1.00         3
     product_question       1.00      1.00      1.00         6
  recent_transactions       1.00      1.00      1.00         4
               thanks       1.00      1.00      1.00         3
       transfer_funds       1.00      1.00      1.00         4

             accuracy                           1.00        44
            macro avg       1.00      1.00      1.00        44
         weighted avg       1.00      1.00      1.00        44
```

**Misclassified examples**

| Text | Expected | Predicted |
|---|---|---|
| (none) | | |

Most common confusions: none

## RAG (retrieval + grounded answers + entitlements + abstention)

| Question | Role | Expected doc | Result |
|---|---|---|---|
| What is the annual fee for the Platinum card? | anonymous | CARD-FEES-001 | PASS |
| Do you charge a foreign transaction fee? | anonymous | CARD-FEES-001 | FAIL |
| How much is the late payment fee? | anonymous | CARD-FEES-001 | PASS |
| What is the cash advance fee? | anonymous | CARD-FEES-001 | PASS |
| How long will a replacement card take to arrive? | anonymous | CARD-LOST-002 | FAIL |
| Am I responsible for fraudulent charges? | anonymous | CARD-LOST-002 | PASS |
| How many days do I have to dispute a transaction? | customer | CARD-DISPUTE-003 | PASS |
| When do I get provisional credit for a dispute? | customer | CARD-DISPUTE-003 | PASS |
| How do I redeem my rewards points? | anonymous | CARD-REWARDS-004 | PASS |
| How much cashback do I get on groceries? | anonymous | CARD-REWARDS-004 | PASS |
| Do I need to notify you before travelling abroad? | anonymous | CARD-TRAVEL-005 | PASS |
| Who decides on credit limit increases? | customer | CARD-CREDIT-006 | PASS |
| Do you sell my personal data? | anonymous | PRIVACY-007 | PASS |
| What is the escalation threshold for disputes? | employee | SOP-DISPUTE-901 | PASS |
| What is the escalation threshold for disputes? | customer | - | PASS (abstained) |
| What's the weather like in London? | anonymous | - | PASS (abstained) |
| Who won the football world cup? | anonymous | - | PASS (abstained) |
| What are the mortgage interest rates for 30 years? | anonymous | - | PASS (abstained) |

## Guardrails

PII leaks: none
