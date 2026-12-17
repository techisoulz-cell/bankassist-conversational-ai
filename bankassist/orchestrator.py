"""The conversation pipeline. Every user turn goes through the same steps:

    1. Mask PII                  (nothing downstream ever sees raw card numbers)
    2. Detect prompt injection   (blocked turns never reach an LLM)
    3. Understand                (ML intent classifier -> LLM zero-shot fallback if unsure; entities)
    4. Route                     (continue flow | context switch | small talk | dialog | RAG |
                                  policy block | human handoff | clarify)
    5. Check output              (re-mask PII as a final safety net)
    6. Audit                     (masked, structured, one event per turn)

Hybrid design: deterministic flows for anything that changes data or moves money;
GenAI (RAG) only for open-ended policy questions, always grounded and cited.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from bankassist.actions.core_banking import CoreBankingAPI
from bankassist.audit.logger import AuditLogger
from bankassist.config import Settings
from bankassist.dialog.flows import FLOWS
from bankassist.dialog.manager import DialogManager
from bankassist.dialog.state import Session, SessionStore
from bankassist.guardrails.injection import detect_injection
from bankassist.guardrails.pii import mask_pii
from bankassist.guardrails.policy import (
    ADVICE_RESPONSE,
    GUARDRAIL_BLOCK_RESPONSE,
    check_output,
    is_financial_advice_request,
)
from bankassist.llm.base import LLMProvider, LLMUnavailable
from bankassist.nlu.classifier import IntentCatalog, IntentClassifier, IntentPrediction
from bankassist.nlu.entities import extract_entities
from bankassist.rag.answerer import RAGAnswerer, RAGResult
from bankassist.rag.loader import load_knowledge_base
from bankassist.rag.retriever import HybridRetriever
from bankassist.schemas import ChatRequest, ChatResponse, Handoff, Source

SMALL_TALK = {
    "greeting": "Hello! I'm the Northwind virtual assistant. I can check balances and transactions, block a card, "
                "dispute a charge, move money between your accounts, or answer questions about our cards.",
    "goodbye": "Thanks for banking with Northwind. Goodbye!",
    "thanks": "You're welcome! Is there anything else I can help with?",
}
CAPABILITIES = ("I can help with balances, recent transactions, blocking a card, disputing a charge, "
                "transfers between your accounts, or questions about card fees and policies.")
# Intents that can interrupt an active flow (context switching)
SWITCHABLE = set(FLOWS) | {"product_question", "agent_handoff", "investment_advice", "credit_limit_increase"}
SWITCH_CONFIDENCE = 0.55


@dataclass
class TurnResult:
    text: str
    route: str
    awaiting_slot: str | None = None
    sources: list[Source] = field(default_factory=list)
    handoff: Handoff | None = None
    rag: RAGResult | None = None
    action: str | None = None
    action_ok: bool | None = None
    flow_intent: str | None = None      # set when the turn was handled by an active flow


class Orchestrator:
    def __init__(self, settings: Settings, llm: LLMProvider, audit: AuditLogger,
                 banking: CoreBankingAPI | None = None):
        self.settings = settings
        self.llm = llm
        self.audit = audit
        self.catalog = IntentCatalog.from_file(settings.intents_path)
        self.classifier = IntentClassifier(self.catalog.examples)
        self.retriever = HybridRetriever(load_knowledge_base(settings.kb_dir))
        self.rag = RAGAnswerer(self.retriever, llm, settings.rag_top_k, settings.rag_min_relevance)
        self.banking = banking or CoreBankingAPI()
        self.dialog = DialogManager(self.banking)
        self.sessions = SessionStore()

    # ---------------------------------------------------------------- NLU
    def understand(self, text: str) -> IntentPrediction:
        prediction = self.classifier.predict(text, self.settings.nlu_ambiguity_margin)
        if prediction.confidence >= self.settings.nlu_confidence_threshold and not prediction.ambiguous:
            return prediction
        # Low confidence: ask the LLM (zero-shot) before giving up. Mock provider returns None.
        try:
            guess = self.llm.classify_intent(text=text, intents=self.catalog.descriptions)
        except LLMUnavailable:
            guess = None
        if guess and guess.confidence >= self.settings.llm_fallback_min_confidence:
            return IntentPrediction(guess.intent, guess.confidence, prediction.ranking, source="llm")
        return prediction

    def _is_confident(self, prediction: IntentPrediction) -> bool:
        return prediction.source == "llm" or (
            prediction.confidence >= self.settings.nlu_confidence_threshold and not prediction.ambiguous
        )

    # ---------------------------------------------------------------- routes
    @staticmethod
    def sources_for(rag: RAGResult) -> list[Source]:
        cited = set(rag.cited_doc_ids)
        seen, sources = set(), []
        for hit in rag.hits:
            c = hit.chunk
            if c.doc_id in cited and c.doc_id not in seen:
                seen.add(c.doc_id)
                sources.append(Source(doc_id=c.doc_id, title=c.title, section=c.section, version=c.version,
                                      effective_date=c.effective_date))
        return sources

    def _handoff(self, session: Session, queue: str, reason: str, customer_id: str | None,
                 intent: str | None) -> TurnResult:
        flow = session.active_flow
        collected = ", ".join(f"{k}={v}" for k, v in (flow.slots.items() if flow else [])) or "none"
        recent = " | ".join(f"{who}: {text}" for who, text in session.history[-4:])
        summary = (f"Customer: {customer_id or 'not authenticated'}. Reason: {reason}. "
                   f"Last intent: {intent or 'unknown'}. Details collected: {collected}. Recent: {recent}")
        session.handed_off = True
        session.fallback_count = 0
        session.flow_stack.clear()
        return TurnResult(
            "I'm connecting you with a Northwind specialist now. I've shared our conversation so you won't "
            "need to repeat yourself.",
            route="handoff",
            handoff=Handoff(queue=queue, reason=reason, summary=summary),
        )

    def _rag_turn(self, session: Session, text: str, role: str) -> TurnResult:
        rag = self.rag.answer(text, role)
        if rag.abstained:
            session.fallback_count += 1
        else:
            session.fallback_count = 0
        return TurnResult(rag.text, route="rag", sources=self.sources_for(rag), rag=rag)

    def _route_intent(self, session: Session, prediction: IntentPrediction, text: str, entities: dict,
                      req: ChatRequest) -> TurnResult:
        intent = prediction.intent
        if intent in SMALL_TALK:
            return TurnResult(SMALL_TALK[intent], route="smalltalk")
        if intent == "investment_advice":
            return TurnResult(ADVICE_RESPONSE, route="policy_block")
        if intent == "agent_handoff":
            return self._handoff(session, "general", "customer_requested_agent", req.customer_id, intent)
        if intent == "credit_limit_increase":
            return self._handoff(session, "credit", "credit_decision_requires_specialist", req.customer_id, intent)
        if intent == "product_question":
            return self._rag_turn(session, text, req.role)
        if intent in FLOWS:
            if FLOWS[intent].requires_auth and not req.customer_id:
                return TurnResult("To help with that I need to know it's you. Please sign in to Northwind online "
                                  "banking or the app, and I'll pick up from there.", route="auth_required")
            turn = self.dialog.start(session, intent, text, entities, req.customer_id)
            return TurnResult(turn.text, route="dialog", awaiting_slot=turn.awaiting_slot, action=turn.action,
                              action_ok=turn.action_result.ok if turn.action_result else None)
        return TurnResult(CAPABILITIES, route="clarify")  # pragma: no cover

    def _low_confidence(self, session: Session, prediction: IntentPrediction, text: str,
                        req: ChatRequest) -> TurnResult:
        # Try the knowledge base: many "unclassifiable" messages are policy questions in unusual wording.
        rag = self.rag.answer(text, req.role)
        if not rag.abstained:
            session.fallback_count = 0
            return TurnResult(rag.text, route="rag", sources=self.sources_for(rag), rag=rag)
        session.fallback_count += 1
        if session.fallback_count >= self.settings.max_fallbacks_before_handoff:
            return self._handoff(session, "general", "repeated_misunderstanding", req.customer_id, None)
        if prediction.ambiguous and len(prediction.ranking) > 1 and prediction.confidence >= 0.25:
            first, second = (self.catalog.labels[i] for i, _ in prediction.ranking[:2])
            return TurnResult(f"Just to be sure, do you want to {first} or {second}?", route="clarify")
        return TurnResult(f"Sorry, I didn't quite get that. {CAPABILITIES}", route="clarify")

    # ---------------------------------------------------------------- main entry
    def handle(self, req: ChatRequest) -> ChatResponse:
        trace_id = str(uuid.uuid4())
        session = self.sessions.get(req.session_id)
        masked, flags = mask_pii(req.message)
        session.add("customer", masked)

        prediction: IntentPrediction | None = None
        injection = detect_injection(masked)
        if injection:
            flags += [f"injection:{name}" for name in injection]
            result = TurnResult(GUARDRAIL_BLOCK_RESPONSE, route="guardrail_block")
        elif is_financial_advice_request(masked):
            flags.append("policy:financial_advice")
            result = TurnResult(ADVICE_RESPONSE, route="policy_block")
        else:
            entities = extract_entities(masked)
            prediction = self.understand(masked)
            result = self._dispatch(session, prediction, masked, entities, req)

        text, output_flags = check_output(result.text)
        flags += output_flags
        session.add("assistant", text)

        if result.flow_intent:   # the turn answered an active flow: report that flow, not the raw classifier guess
            intent, confidence, source = result.flow_intent, None, "dialog_state"
        elif prediction:
            intent, confidence, source = prediction.intent, round(prediction.confidence, 3), prediction.source
        else:
            intent, confidence, source = None, None, None
        response = ChatResponse(
            trace_id=trace_id,
            text=text,
            route=result.route,
            intent=intent,
            confidence=confidence,
            intent_source=source,
            awaiting_slot=result.awaiting_slot,
            sources=result.sources,
            handoff=result.handoff,
            guardrail_flags=flags,
        )
        self._audit(req, response, masked, result)
        return response

    def _dispatch(self, session: Session, prediction: IntentPrediction, text: str, entities: dict,
                  req: ChatRequest) -> TurnResult:
        flow = session.active_flow
        if flow is not None:
            if self.dialog.is_cancel(text):
                turn = self.dialog.cancel(session)
                return TurnResult(turn.text, route="dialog", flow_intent=flow.intent)
            # 1) Structured answer to the pending question (entity, yes/no)?
            turn = self.dialog.try_continue(session, text, entities, req.customer_id, free_text=False)
            if turn is None:
                strong_switch = (prediction.intent in SWITCHABLE and prediction.intent != flow.intent
                                 and prediction.confidence >= SWITCH_CONFIDENCE)
                if strong_switch:
                    # 2) Context switch: handle the new request, then bring the user back.
                    result = self._route_intent(session, prediction, text, entities, req)
                    if session.active_flow is flow and result.route != "handoff":
                        result.text = f"{result.text}\n\n{self.dialog.reprompt(session)}"
                        result.awaiting_slot = flow.awaiting or ("confirmation" if flow.confirming else None)
                    return result
                # 3) Free-text answer (e.g. merchant name)?
                turn = self.dialog.try_continue(session, text, entities, req.customer_id, free_text=True)
            if turn is not None:
                result = TurnResult(turn.text, route="dialog", awaiting_slot=turn.awaiting_slot,
                                    action=turn.action, flow_intent=flow.intent,
                                    action_ok=turn.action_result.ok if turn.action_result else None)
                if turn.completed and session.active_flow is not None:   # resume a suspended flow
                    result.text = f"{result.text}\n\n{self.dialog.reprompt(session)}"
                    result.awaiting_slot = session.active_flow.awaiting
                return result
            return TurnResult(f"Sorry, I didn't catch that. {self.dialog.reprompt(session)}", route="dialog",
                              awaiting_slot=flow.awaiting or ("confirmation" if flow.confirming else None),
                              flow_intent=flow.intent)

        if self._is_confident(prediction):
            if prediction.intent != "product_question":
                session.fallback_count = 0
            return self._route_intent(session, prediction, text, entities, req)
        return self._low_confidence(session, prediction, text, req)

    def _audit(self, req: ChatRequest, response: ChatResponse, masked: str, result: TurnResult) -> None:
        rag = result.rag
        self.audit.log({
            "trace_id": response.trace_id,
            "session_id": req.session_id,
            "channel": req.channel,
            "customer_id": req.customer_id,
            "role": req.role,
            "user_text_masked": masked,
            "response_text": response.text,
            "route": response.route,
            "intent": response.intent,
            "confidence": response.confidence,
            "intent_source": response.intent_source,
            "action": result.action,
            "action_ok": result.action_ok,
            "retrieved_chunks": [h.chunk.chunk_id for h in rag.hits] if rag else [],
            "cited_doc_ids": rag.cited_doc_ids if rag else [],
            "rag_abstain_reason": rag.reason if rag and rag.abstained else None,
            "model": rag.model if rag else None,
            "prompt_version": self.settings.prompt_version if rag else None,
            "input_tokens": rag.input_tokens if rag else 0,
            "output_tokens": rag.output_tokens if rag else 0,
            "handoff_queue": response.handoff.queue if response.handoff else None,
            "guardrail_flags": response.guardrail_flags,
        })
