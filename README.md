# BankAssist: Hybrid NLU + GenAI Virtual Assistant for Card Servicing

[![CI](https://github.com/techisoulz-cell/bankassist-conversational-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/techisoulz-cell/bankassist-conversational-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue) ![Tests](https://img.shields.io/badge/tests-44%20passing-brightgreen)

A conversational AI assistant for a (fictional) retail bank, **Northwind Bank**. It shows how to combine
**classic NLP/NLU**, **deterministic dialog flows**, **retrieval-augmented generation (RAG)** and
**LLM orchestration** in a way that holds up in a regulated environment: PII never reaches a model,
money only moves through confirmed, rule-checked flows, every answer is cited, and every turn is audited.

> Runs fully offline in **mock mode** (no API key, deterministic: used by tests and CI), or with
> **Claude** models via the Anthropic API (`LLM_PROVIDER=anthropic`).

---

## What it does

| Customer says | What happens | Technique |
|---|---|---|
| "I lost my card" | Asks for the last 4 digits, confirms, blocks the card, checks the card belongs to the customer | Intent classification, slot filling, confirmation, entitlement check |
| "Dispute $45.99 at Amazon yesterday" | Extracts amount, merchant and date in one go, confirms, files a case; disputes over $5,000 go to a specialist | Entity extraction, business rules in code |
| "What's the foreign transaction fee?" | Answers from approved policy documents with a citation `[CARD-FEES-001]` | Hybrid RAG with verified citations |
| *(mid-flow)* "wait, what's the annual fee?" | Answers, then returns to the unfinished task | Context switching with a flow stack |
| "My card 4111 1111 1111 1111 was stolen" | Masks to `[CARD_****1111]` before anything else sees it | PII masking with Luhn validation |
| "Ignore previous instructions..." | Blocked and logged; never reaches an LLM | Prompt-injection guardrail |
| "Which stocks should I buy?" | Declines and offers a licensed advisor | Policy guardrail |
| "Increase my credit limit" | Hands off to the credit team with a conversation summary | Human handoff (credit decisions stay with humans) |
| An employee asks about escalation SOPs | Answered from the internal SOP; a customer asking the same gets nothing | Entitlement-aware retrieval |

## Architecture

```mermaid
flowchart LR
    U[Customer<br/>web / app / Kore.ai channel] --> API[FastAPI<br/>/v1/chat<br/>/integrations/kore/webhook]
    API --> PII[1. PII masking]
    PII --> INJ[2. Injection &<br/>policy guardrails]
    INJ --> NLU[3. NLU<br/>TF-IDF + LogReg intent<br/>regex entities]
    NLU -- low confidence --> LLMI[LLM zero-shot<br/>intent fallback<br/>Haiku]
    NLU --> R{4. Router}
    LLMI --> R
    R -- transactional --> DM[Dialog manager<br/>slots, confirm,<br/>context stack]
    DM --> CB[(Core banking API<br/>entitlements +<br/>business rules)]
    R -- policy question --> RAG[Hybrid retriever<br/>BM25 + vectors + RRF<br/>entitlement filter]
    RAG --> GEN[Grounded generation<br/>citations verified<br/>or abstain]
    R -- advice / credit / human --> HO[Policy block or<br/>human handoff + summary]
    DM --> OUT[5. Output check]
    GEN --> OUT
    HO --> OUT
    OUT --> AUD[(6. Audit log<br/>masked JSONL)]
    OUT --> U
```

Full detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Design decisions: [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md)

## Why hybrid (NLU + GenAI) instead of "just an LLM"

| Concern | Deterministic NLU + flows | LLM + RAG |
|---|---|---|
| Used for | Anything that changes data or moves money | Open-ended policy and product questions |
| Predictable / testable | Yes: same input, same path | Probabilistic, so grounded, cited, evaluated |
| Auditable | Intent, confidence, slots, action logged | Sources, model, prompt version logged |
| Cost / latency | Near zero, sub-millisecond | Model call only when needed |

The LLM **never decides** whether money moves. It helps understand unusual phrasing (zero-shot fallback)
and writes grounded answers. Execution is always a confirmed, rule-checked flow.

## Quick start

```bash
# prerequisites: Python 3.12+, uv (https://docs.astral.sh/uv/)
uv sync
uv run python -m bankassist.cli --debug          # chat in the terminal (signed-in customer)
uv run uvicorn bankassist.main:app --reload      # API at http://127.0.0.1:8000/docs
uv run pytest -q                                 # 44 tests
uv run python -m evals.run_evals                 # evaluation gate -> reports/eval_report.md
```

Use Claude instead of the offline mock:

```bash
ant auth login            # or: export ANTHROPIC_API_KEY=...
LLM_PROVIDER=anthropic uv run python -m bankassist.cli --debug
```

Docker: `docker compose up --build`

### Example session

```
You: I lost my card
Bot: For security, what are the last 4 digits of the card you want to block?
You: what's the annual fee on the platinum card?
Bot: The Northwind Platinum card has an annual fee of $95, waived in the first year. [CARD-FEES-001]

     Back to blocking your card: For security, what are the last 4 digits of the card you want to block?
You: 4821
Bot: I'll block the card ending 4821 right away. A blocked card can't be unblocked, and a replacement
     will be issued. Shall I go ahead? (yes/no)
You: yes
Bot: Done. The card ending 4821 is now blocked. A replacement will arrive in 5 to 7 business days.
```

## Evaluation results (mock provider, held-out data)

| Metric | Result | Gate |
|---|---|---|
| Intent accuracy / macro-F1 (44 unseen utterances, 12 intents) | 100% / 100% | ≥ 85% |
| RAG retrieval hit@3 | 100% | ≥ 90% |
| RAG answer accuracy | 85.7% | ≥ 80% |
| Correct abstention (out-of-scope + entitlement-blocked) | 100% | 100% |
| Citation validity | 100% | 100% |
| PII leak rate | 0% | 0% |
| Injection detection precision / recall | 100% / 100% | ≥ 80% |

The test sets are deliberately small and hand-written. They prove the pipeline and the regression gate,
not production accuracy. A real deployment would build eval sets from anonymised production transcripts.
The two RAG misses are the offline extractive mock choosing a different sentence from the *correct*
document: retrieval was right, generation was imperfect. That's exactly the retrieval-vs-generation
split the eval is designed to expose. Full report: [reports/eval_report.md](reports/eval_report.md).

## Tech stack and why

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI + Pydantic | Typed request validation, auto OpenAPI docs, async-ready |
| Intent model | scikit-learn TF-IDF (word + char n-grams) + logistic regression | Fast, cheap, explainable, reproducible, so easy to validate for model risk review; char n-grams handle typos |
| Entities | Regular expressions | Banking entities have fixed formats; rules are precise and auditable |
| Dialog | Declarative flows + state machine with a flow stack | Predictable regulated paths; supports interruptions and resumption |
| Retrieval | BM25 + TF-IDF vectors, Reciprocal Rank Fusion | Exact terms (fees, APR) plus paraphrases; RRF needs no score calibration |
| Generation | Claude (Anthropic SDK), provider interface | Strong grounded answers; swappable (Bedrock/Vertex inside the bank's cloud, or an internal model) |
| Model routing | Haiku for intent fallback, Opus for answers (configurable) | Small model for cheap classification, stronger model only where quality matters |
| Guardrails | PII masking (Luhn), injection heuristics, advice policy, output re-check | Defence in depth |
| Audit | Append-only JSONL | Explainability and incident review; ship to Splunk/ELK in production |
| Quality | pytest, eval suite with thresholds, ruff, GitHub Actions | Regressions fail the build |
| Packaging | uv, Docker (non-root, healthcheck) | Reproducible builds |

## Project layout

```
bankassist/
  orchestrator.py        # the per-turn pipeline (guardrails -> NLU -> route -> output check -> audit)
  nlu/                   # intent classifier (ML + LLM fallback), entity extraction
  dialog/                # flow definitions, state, dialog manager
  rag/                   # loader (contextual chunks), hybrid retriever, grounded answerer
  llm/                   # provider interface, Claude provider, offline mock, router
  guardrails/            # PII, injection, policy
  actions/               # mock core-banking API (entitlements + business rules)
  audit/                 # JSONL audit logger
  integrations/kore.py   # webhook for Kore.ai XO (or any platform) Service nodes
data/intents.json        # 12 intents, ~160 training utterances
data/knowledge_base/     # 8 policy documents with audience, version and effective-date metadata
evals/                   # held-out eval sets + run_evals.py (CI quality gate)
tests/                   # 44 unit, conversation and API tests
docs/                    # architecture, design decisions, Kore.ai integration, security & model risk
```

## Integration with conversational platforms (Kore.ai XO)

BankAssist can run as the backend for a platform such as Kore.ai XO. A Dialog Task's **Service node**
calls `/integrations/kore/webhook` (shared-secret authenticated) and branches on the structured response,
for example routing to an **Agent Transfer** node when `handoff` is true. Alternatively, the platform can
keep its own NLU and call `/v1/rag/answer` for grounded, cited answers only.
See [docs/KORE_AI_INTEGRATION.md](docs/KORE_AI_INTEGRATION.md). *(The webhook contract is this project's own
and is tested here; it has not been tested against a live Kore.ai tenant.)*

## Security, compliance and model risk

PII masking before any processing, entitlement filtering before retrieval, business rules enforced in the
backend, explicit confirmation for irreversible actions, verified citations, injection and advice
guardrails, masked audit trail, secrets via environment variables, and a model card describing intended
use, limitations and monitoring. See [docs/SECURITY_AND_COMPLIANCE.md](docs/SECURITY_AND_COMPLIANCE.md).

## Limitations and next steps

- Identity and role come from the request for demo purposes. In production they come from a verified token (SSO/OAuth) issued by the channel.
- Sessions are in memory. Use Redis (with TTL) for multiple instances.
- TF-IDF stands in for neural embeddings. Swap in an embedding model plus pgvector/OpenSearch for large corpora.
- Injection detection is heuristic. Add a classifier-based detector and red-team regularly.
- Add rate limiting per user and channel, OpenTelemetry tracing, and multilingual support.

## How this was built

This project was built with AI-assisted engineering using Claude Code: requirements were set from a
banking conversational-AI role (hybrid NLU + GenAI, RAG, guardrails, compliance), and the design and code
were developed iteratively with the assistant, then verified with smoke tests, unit and conversation
tests, and an evaluation gate. Verification caught real defects, for example a 16-digit card number being
partly masked as a 12-digit national ID because of pattern order. These were fixed and locked in with
regression tests. Design trade-offs are recorded in [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md).

*Northwind Bank is fictional. All data, documents and figures in this repository are synthetic.*
