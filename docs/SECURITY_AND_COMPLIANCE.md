# Security, compliance and model risk

## 1. Controls implemented

| Risk | Control | Where |
|---|---|---|
| PII exposure to models or logs | Mask cards (Luhn-validated), accounts, SSN, national IDs, phones, emails **before** any processing; re-mask output | `guardrails/pii.py`, `guardrails/policy.py` |
| Prompt injection (direct) | Pattern detection; blocked turns never reach an LLM | `guardrails/injection.py` |
| Prompt injection (via documents) | Sources wrapped as data; system prompt says to ignore instructions inside them; only approved documents indexed | `rag/answerer.py` |
| Excessive agency | LLM cannot execute actions; deterministic flows plus backend checks do | `dialog/`, `actions/` |
| Unauthorised actions | Authentication gate for account intents; card/account ownership checked in the backend | `orchestrator.py`, `actions/core_banking.py` |
| Costly mistakes | Explicit confirmation for irreversible actions; transfer limit; dispute escalation threshold | `dialog/flows.py`, `actions/` |
| Data leakage across roles | Audience entitlements enforced before retrieval ranking | `rag/retriever.py` |
| Hallucination / misinformation | Relevance gate, grounding prompt, abstention contract, citation verification | `rag/answerer.py` |
| Unlicensed advice | Investment/tax/credit advice detection and refusal; credit decisions handed to humans | `guardrails/policy.py`, `orchestrator.py` |
| Information disclosure in errors | Generic 500 response; details logged server-side only | `main.py` |
| Webhook spoofing | Shared secret, constant-time comparison; disabled when unset | `integrations/kore.py` |
| Input abuse | Length and character validation on all request fields | `schemas.py` |
| Secrets | Environment variables / platform secret store; `.env` git-ignored | `config.py`, `.gitignore` |
| Container hardening | Non-root user, slim base image, healthcheck | `Dockerfile` |
| Traceability | Masked, structured audit event per turn with model and prompt version | `audit/logger.py` |

## 2. Gaps to close before production
- Identity and role from a verified token (OAuth/OIDC) issued by the channel, not from the request body.
- Rate limiting and abuse detection per user, session and channel (API gateway).
- Signed webhooks (HMAC of body + timestamp) or mutual TLS.
- Classifier-based injection detection, and regular red-team exercises.
- Data retention and deletion policy for audit logs aligned to regulatory requirements.
- Third-party risk assessment of the LLM provider (data processing location, retention, training use),
  or hosting models inside the bank's cloud account.
- Threat model review and penetration test; post-implementation review feeding back into the design.

## 3. Model card (for model risk review)

| Item | Description |
|---|---|
| **Purpose** | Card servicing assistant: balances, transactions, card blocking, disputes, internal transfers, policy Q&A |
| **Out of scope** | Investment, tax, legal or credit advice; credit decisions; account opening |
| **Models** | (1) Intent classifier: TF-IDF + logistic regression trained on `data/intents.json` (12 intents, ~160 utterances). (2) Optional LLM (Claude Haiku) for zero-shot intent fallback below 0.35 confidence. (3) Optional LLM (Claude Opus, low effort) for grounded answers. |
| **Data** | Synthetic training utterances and synthetic policy documents. No customer data. |
| **Performance** | See `reports/eval_report.md`: held-out intent accuracy, RAG hit rate, answer accuracy, abstention, citation validity, guardrail detection. Test sets are small and synthetic. |
| **Known limitations** | Small training set; English only; heuristic injection detection; TF-IDF retrieval is weaker on paraphrase than neural embeddings; mock generator is extractive. |
| **Human oversight** | Confirmation before actions; handoff on request, for credit decisions and after repeated misunderstanding. |
| **Monitoring** | Track from audit events: intent confidence distribution, fallback/clarify rate, abstention rate, handoff rate by reason, guardrail flags, token cost. Review misclassified and abstained turns weekly; add to training and eval sets. |
| **Change control** | Any change to utterances, thresholds, prompts or models must pass `pytest` and the eval gate in CI; `prompt_version` is recorded in every RAG audit event. |
