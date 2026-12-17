# Integrating with Kore.ai XO (or another conversational platform)

> The webhook contract below is defined and tested in this repository. It has **not** been tested against
> a live Kore.ai tenant. Platform screens and option names change between releases, so check the current
> Kore.ai documentation when configuring.

## Concept mapping

| Kore.ai XO concept | BankAssist equivalent |
|---|---|
| Virtual Assistant | The whole service |
| Intent (ML + Fundamental Meaning + Knowledge Graph engines, Ranking & Resolver) | `IntentClassifier` (ML) + LLM zero-shot fallback + confidence / ambiguity rules |
| Entity node | Slot in a `FlowSpec`, filled by `extract_entities` |
| Confirmation node | `confirm_template` + yes/no handling |
| Service node (REST call) | `CoreBankingAPI` actions; also how Kore.ai calls this service |
| Script / Logic nodes | `DialogManager` and orchestrator routing |
| Agent Transfer node | `handoff` response with `queue` and `summary` |
| Knowledge Graph / Search AI (RAG) | `HybridRetriever` + `RAGAnswerer` |
| Universal Bot (routing to child bots) | Router pattern in `orchestrator.py` |
| Batch testing / conversation testing | `tests/` and `evals/` |
| Analytics (containment, failed utterances) | Audit log fields (`route`, `intent`, `confidence`, `handoff_queue`) |

## Option A: Kore.ai owns the channel, BankAssist owns the logic

1. In a Dialog Task, add a **Service node** that POSTs to `https://<host>/integrations/kore/webhook`.
2. Add a header `X-Webhook-Secret: <secret>` (stored in Kore.ai environment variables, not hard-coded).
3. Map platform context to the body:

```json
{
  "session_id": "<platform session id>",
  "message": "<user utterance>",
  "user_id": "<authenticated customer id, if the channel has one>",
  "channel": "kore"
}
```

4. The response:

```json
{
  "text": "I'll block the card ending 4821 right away... Shall I go ahead? (yes/no)",
  "intent": "block_card",
  "confidence": 0.916,
  "route": "dialog",
  "awaiting_slot": "confirmation",
  "handoff": false,
  "handoff_queue": null,
  "handoff_summary": null,
  "sources": [],
  "trace_id": "6f0c..."
}
```

5. Branch in the Dialog Task: show `text`; if `handoff` is true, go to an **Agent Transfer** node and pass
   `handoff_summary` to the agent desktop; use `trace_id` to correlate platform logs with BankAssist audit events.

## Option B: Kore.ai owns NLU and flows, BankAssist answers knowledge questions

Keep intents and dialog tasks in Kore.ai, and call `POST /v1/rag/answer` from a Service node only for
FAQ/policy questions:

```json
{ "question": "What is the foreign transaction fee?", "role": "customer" }
```

The response carries `text`, `abstained`, `reason` and `sources` (doc id, title, section, version,
effective date) for display and audit.

## Security notes
- Webhook secret compared in constant time (`hmac.compare_digest`); endpoint disabled if no secret is configured.
- In production, prefer mutual TLS or signed requests (HMAC of the body with a timestamp) over a static shared secret.
- Customer identity must come from the platform's authenticated session, never from the user's text.
