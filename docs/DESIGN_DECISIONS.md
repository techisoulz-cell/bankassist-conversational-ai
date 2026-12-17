# Design decisions (lightweight ADRs)

Each decision lists the context, the choice, the alternatives considered and the trade-off accepted.

## ADR-001: Hybrid NLU + GenAI instead of an LLM-only assistant
- **Context:** Banking assistants execute regulated actions (block card, move money) and answer policy questions.
- **Decision:** Deterministic intent → flow → backend for transactions; LLM + RAG only for open-ended questions.
- **Alternatives:** An LLM agent with tools for everything.
- **Trade-off:** More upfront design of intents and flows, in exchange for predictable, testable and auditable
  transactional paths, lower cost, and no risk of a model "deciding" to move money.

## ADR-002: Classic ML intent classifier with LLM fallback
- **Decision:** TF-IDF + logistic regression first; zero-shot LLM classification only below a confidence threshold.
- **Why:** Sub-millisecond, free per request, reproducible, explainable (feature weights), easy to validate.
  Character n-grams handle typos. The LLM covers the long tail of unusual phrasing.
- **Alternatives:** LLM-only classification (higher cost and latency, harder to validate); fine-tuned
  transformer (better accuracy at scale, but needs more data and MLOps).
- **Thresholds:** confidence 0.35, ambiguity margin 0.05. Tuned against the held-out eval set and
  configurable via environment variables.

## ADR-003: Regex entity extraction
- **Decision:** Rules for amounts, card digits, account types, dates and merchants.
- **Why:** These entities have fixed formats; rules are precise, fast and auditable. Ambiguity
  (for example a bare "500") is resolved by dialog context: it's only read as an amount when the bot just asked for one.
- **Alternative:** ML/LLM extraction for free-form entities (a sensible next step for merchant names).

## ADR-004: Mask PII first, and keep the last four digits
- **Decision:** Masking is step one of the pipeline; tokens keep the last four digits (`[CARD_****1111]`).
- **Why:** Nothing downstream (NLU, LLM, logs) ever sees full numbers, yet the assistant can still refer to
  "the card ending 1111" and fill the card slot. Cards are Luhn-validated and masked before national-ID
  patterns, after testing showed pattern order matters.

## ADR-005: Explicit confirmation before irreversible actions
- **Decision:** Block-card, dispute and transfer flows require "yes" after showing exactly what will happen.
- **Why:** Prevents misunderstandings from becoming costly actions; creates a clear consent record in the audit log.

## ADR-006: Business rules live in the backend, not the conversation
- **Decision:** Ownership checks, transfer limits and dispute escalation thresholds are enforced in `CoreBankingAPI`.
- **Why:** Even if NLU, a prompt or a model is wrong or manipulated, the action layer refuses invalid
  operations. Defence in depth.

## ADR-007: Hybrid retrieval (BM25 + vectors) with Reciprocal Rank Fusion
- **Why:** Banking questions mix exact terms ("APR", "cash advance") and paraphrases ("fee for using my card
  overseas"). RRF merges rankings without calibrating different score scales.
- **Note:** TF-IDF vectors stand in for neural embeddings so the project runs offline; the retriever
  interface allows swapping in an embedding model and a vector database.

## ADR-008: Entitlement filtering before ranking
- **Why:** Prompt instructions are not access control. If restricted text reaches the prompt, it can leak.
  Filtering by audience before retrieval guarantees it never does.

## ADR-009: Abstain rather than guess; verify citations
- **Decision:** Relevance gate before generation; `INSUFFICIENT_CONTEXT` contract; answers without
  citations, or citing documents that weren't retrieved, are rejected.
- **Why:** In financial services a wrong answer is worse than "I don't know, let me connect you to an agent."

## ADR-010: Provider-neutral LLM interface plus a deterministic mock
- **Why:** The bank may need models in its own cloud account (Bedrock/Vertex) or on-premises; business logic
  must not depend on one vendor SDK. The mock makes tests and CI deterministic, free and runnable without secrets.
- **Model routing:** small model (Haiku) for intent fallback; stronger model (Opus, low effort) for grounded
  answers. Both configurable. Claude requests enable server-side refusal fallback, and refusals are treated as abstentions.

## ADR-011: Context switching with a flow stack
- **Decision:** A confident, different intent during a flow is handled, then the user is brought back
  ("Back to blocking your card: ..."). Structured answers (entities, yes/no) are checked before topic
  switches; free text (merchant names) only after.
- **Why:** Real conversations are not linear; users ask side questions mid-task.

## ADR-012: Human handoff with a summary
- **Decision:** Hand off on explicit request, for credit decisions (policy), and after two consecutive
  misunderstandings, passing a structured summary (customer, reason, intent, collected details, recent turns).
- **Why:** Customers shouldn't repeat themselves; containment shouldn't be pursued at the cost of experience.

## ADR-013: Evals as a CI gate
- **Decision:** `evals/run_evals.py` measures NLU, RAG and guardrails separately on held-out data, writes a
  report, and fails the build below thresholds.
- **Why:** Changes to utterances, thresholds or prompts can silently degrade quality; evals turn that into a
  failing build.
