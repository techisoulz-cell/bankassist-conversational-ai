# Architecture

## 1. Request lifecycle (one customer turn)

```
POST /v1/chat  {session_id, message, customer_id, role, channel}
  │
  ├─ Pydantic validation (lengths, allowed characters)                       schemas.py
  ├─ 1. mask_pii(message)  → "[CARD_****1111]", "[EMAIL]", ...               guardrails/pii.py
  ├─ 2. detect_injection / is_financial_advice_request                       guardrails/
  │      └─ blocked → safe canned response (no LLM call)
  ├─ 3. NLU
  │      ├─ extract_entities(masked) → amount, card_last4, accounts, date    nlu/entities.py
  │      └─ IntentClassifier.predict → intent, confidence, top-3, ambiguous  nlu/classifier.py
  │            └─ if confidence < 0.35 or ambiguous → LLM zero-shot (Haiku)  llm/anthropic_provider.py
  ├─ 4. Route                                                                 orchestrator.py
  │      ├─ active flow?  cancel │ structured answer │ context switch │ free-text answer
  │      ├─ small talk → template
  │      ├─ transactional intent → auth gate → DialogManager                 dialog/manager.py
  │      │      └─ slots → confirmation → CoreBankingAPI (entitlements + rules)  actions/
  │      ├─ product_question → RAGAnswerer                                   rag/answerer.py
  │      │      └─ HybridRetriever (entitlement filter → BM25 + TF-IDF → RRF)
  │      │      └─ relevance gate → LLM → citation verification → answer or abstain
  │      ├─ investment_advice → policy response
  │      ├─ credit_limit_increase / agent_handoff → handoff with summary
  │      └─ low confidence → try RAG → clarify → handoff after 2 failures
  ├─ 5. check_output → re-mask any PII in the reply
  └─ 6. AuditLogger.log(event)  (masked, one JSON line per turn)               audit/logger.py
```

## 2. Components

| Component | Responsibility | Key design choice |
|---|---|---|
| `orchestrator.py` | Runs the pipeline for every turn; owns routing | Single place to see and test the whole decision flow |
| `nlu/classifier.py` | Intent classification | TF-IDF word (1-2) + char (3-5) n-grams, logistic regression, `class_weight=balanced`; confidence + ambiguity margin |
| `nlu/entities.py` | Slot values | Regex per entity type; runs on masked text |
| `dialog/flows.py` | Declarative flow specs | Slots, auth requirement, confirmation template, backend action, handoff queue |
| `dialog/manager.py` | Executes flows | Slot filling, yes/no confirmation, cancel, flow stack for interruptions |
| `dialog/state.py` | Session state | In-memory; Redis in production |
| `actions/core_banking.py` | Backend actions | Re-checks ownership and business limits regardless of the conversation |
| `rag/loader.py` | Knowledge ingestion | Front-matter metadata (doc_id, audience, version, effective date); section chunks with contextual header |
| `rag/retriever.py` | Retrieval | Entitlement filter first, BM25 + TF-IDF cosine, Reciprocal Rank Fusion (k=60) |
| `rag/answerer.py` | Grounded generation | Relevance gate, grounding prompt, `INSUFFICIENT_CONTEXT` contract, citation verification |
| `llm/` | Model access | Provider protocol; Claude provider with model routing and refusal fallback; deterministic mock |
| `guardrails/` | Safety | PII (Luhn-validated cards), injection patterns, advice policy, output re-mask |
| `audit/logger.py` | Traceability | Append-only JSONL with trace id, intent, confidence, sources, model, prompt version, tokens, flags |
| `integrations/kore.py` | Platform webhook | Shared-secret auth (constant-time compare), structured response for Dialog Task branching |

## 3. Data model

**Intent catalogue** (`data/intents.json`): name, label (for clarifying questions), description (for LLM
zero-shot), utterances (training data).

**Knowledge documents** (`data/knowledge_base/*.md`):

```
---
doc_id: CARD-FEES-001
title: Credit Card Fees and Charges
audience: public            # public | customer | employee
version: 3.2
effective_date: 2026-07-01
owner: Cards Product
---
## Section heading
Section text...
```

**Audit event** (one per turn): `ts, trace_id, session_id, channel, customer_id, role, user_text_masked,
response_text, route, intent, confidence, intent_source, action, action_ok, retrieved_chunks, cited_doc_ids,
rag_abstain_reason, model, prompt_version, input_tokens, output_tokens, handoff_queue, guardrail_flags`.

## 4. Entitlements

| Role | Can retrieve | Can run account flows |
|---|---|---|
| anonymous | public | No (auth required) |
| customer | public + customer | Yes, own accounts and cards only (checked in the backend) |
| employee | public + customer + employee | Yes (demo) |

Filtering happens **before** ranking, so restricted content never enters the candidate set, the prompt or
the response.

## 5. Production deployment view

```
Channels (web, app, IVR, Teams) ─► Kore.ai XO / channel gateway ─► API gateway (auth, rate limits, WAF)
                                                                        │
                                                         BankAssist containers (stateless, autoscaled)
                                                          │        │          │            │
                                                       Redis   Vector store  LLM via bank's   Core banking /
                                                     (sessions) (pgvector/   cloud (Bedrock/   card mgmt APIs
                                                                OpenSearch)  Vertex) or direct
                                                          │
                                         Audit/log pipeline (Splunk/ELK) + metrics/tracing (OpenTelemetry)
```
