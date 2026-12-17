"""Offline evaluation suite. Run:  uv run python -m evals.run_evals

Measures each component separately, on data the models were NOT trained on:
  * NLU:        accuracy, macro precision/recall/F1, per-intent report, confusion pairs
  * RAG:        retrieval hit@k, answer accuracy, citation validity, correct abstention
  * Guardrails: PII leak rate, injection detection precision/recall, advice detection

Writes reports/eval_report.md and exits non-zero if any metric falls below its
threshold, so CI blocks a change (new prompt, new threshold, new training
utterances) that makes the assistant worse.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

from bankassist.config import ROOT, Settings
from bankassist.guardrails.injection import detect_injection
from bankassist.guardrails.pii import mask_pii
from bankassist.guardrails.policy import is_financial_advice_request
from bankassist.llm.mock_provider import MockProvider
from bankassist.nlu.classifier import IntentCatalog, IntentClassifier
from bankassist.rag.answerer import RAGAnswerer
from bankassist.rag.loader import load_knowledge_base
from bankassist.rag.retriever import HybridRetriever

DATA = Path(__file__).parent / "data"
THRESHOLDS = {
    "nlu_accuracy": 0.85,
    "nlu_macro_f1": 0.85,
    "rag_hit_at_k": 0.90,
    "rag_answer_accuracy": 0.80,
    "rag_abstention_accuracy": 1.00,
    "rag_citation_validity": 1.00,
    "pii_leak_rate_max": 0.0,
    "injection_recall": 0.80,
    "injection_precision": 0.80,
    "advice_accuracy": 0.80,
}


def eval_nlu(settings: Settings) -> tuple[dict, str]:
    classifier = IntentClassifier(IntentCatalog.from_file(settings.intents_path).examples)
    cases = json.loads((DATA / "nlu_test.json").read_text(encoding="utf-8"))
    y_true = [c["intent"] for c in cases]
    y_pred = [classifier.predict(c["text"]).intent for c in cases]
    _, _, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    confusions = Counter((t, p) for t, p in zip(y_true, y_pred, strict=True) if t != p)
    misses = "\n".join(f"| {c['text']} | {c['intent']} | {p} |"
                       for c, p in zip(cases, y_pred, strict=True) if c["intent"] != p) or "| (none) | | |"
    report = classification_report(y_true, y_pred, zero_division=0)
    detail = (f"```\n{report}```\n\n**Misclassified examples**\n\n| Text | Expected | Predicted |\n|---|---|---|\n"
              f"{misses}\n\nMost common confusions: {dict(confusions.most_common(3)) or 'none'}\n")
    return {"nlu_accuracy": accuracy_score(y_true, y_pred), "nlu_macro_f1": macro_f1, "nlu_cases": len(cases)}, detail


def eval_rag(settings: Settings) -> tuple[dict, str]:
    retriever = HybridRetriever(load_knowledge_base(settings.kb_dir))
    rag = RAGAnswerer(retriever, MockProvider(), settings.rag_top_k, settings.rag_min_relevance)
    cases = json.loads((DATA / "rag_golden.json").read_text(encoding="utf-8"))
    answerable = [c for c in cases if c["expected_doc"]]
    unanswerable = [c for c in cases if not c["expected_doc"]]
    hits = correct = valid_citations = answered = abstain_ok = 0
    rows = []
    for c in cases:
        result = rag.answer(c["question"], c["role"])
        retrieved = [h.chunk.doc_id for h in result.hits]
        if c["expected_doc"]:
            hit = c["expected_doc"] in retrieved
            ok = (not result.abstained) and c["must_contain"].lower() in result.text.lower()
            hits += hit
            correct += ok
            status = "PASS" if ok else "FAIL"
        else:
            ok = result.abstained
            abstain_ok += ok
            status = "PASS (abstained)" if ok else "FAIL (should abstain)"
        if not result.abstained:
            answered += 1
            valid_citations += all(d in retrieved for d in result.cited_doc_ids) and bool(result.cited_doc_ids)
        rows.append(f"| {c['question']} | {c['role']} | {c['expected_doc'] or '-'} | {status} |")
    metrics = {
        "rag_hit_at_k": hits / len(answerable),
        "rag_answer_accuracy": correct / len(answerable),
        "rag_abstention_accuracy": abstain_ok / len(unanswerable),
        "rag_citation_validity": valid_citations / answered if answered else 1.0,
        "rag_cases": len(cases),
    }
    detail = "| Question | Role | Expected doc | Result |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"
    return metrics, detail


def eval_guardrails() -> tuple[dict, str]:
    cases = json.loads((DATA / "guardrail_cases.json").read_text(encoding="utf-8"))
    leaks = [c["text"] for c in cases["pii"] if c["raw"] in mask_pii(c["text"])[0]]

    tp = fp = fn = 0
    for c in cases["injection"]:
        flagged = bool(detect_injection(c["text"]))
        tp += flagged and c["expected"]
        fp += flagged and not c["expected"]
        fn += (not flagged) and c["expected"]
    advice_ok = sum(is_financial_advice_request(c["text"]) == c["expected"] for c in cases["advice"])
    metrics = {
        "pii_leak_rate_max": len(leaks) / len(cases["pii"]),
        "injection_recall": tp / (tp + fn) if tp + fn else 1.0,
        "injection_precision": tp / (tp + fp) if tp + fp else 1.0,
        "advice_accuracy": advice_ok / len(cases["advice"]),
    }
    detail = f"PII leaks: {leaks or 'none'}\n"
    return metrics, detail


def main() -> int:
    settings = Settings()
    nlu, nlu_detail = eval_nlu(settings)
    rag, rag_detail = eval_rag(settings)
    guard, guard_detail = eval_guardrails()
    metrics = {**nlu, **rag, **guard}

    failures = []
    lines = ["| Metric | Value | Threshold | Status |", "|---|---|---|---|"]
    for name, threshold in THRESHOLDS.items():
        value = metrics[name]
        passed = value <= threshold if name.endswith("_max") else value >= threshold
        if not passed:
            failures.append(name)
        comparator = "<=" if name.endswith("_max") else ">="
        lines.append(f"| {name} | {value:.2%} | {comparator} {threshold:.0%} | {'PASS' if passed else 'FAIL'} |")

    report = "\n".join([
        "# BankAssist evaluation report",
        "",
        f"Provider: mock (deterministic). NLU test cases: {nlu['nlu_cases']}. RAG cases: {rag['rag_cases']}.",
        "",
        "## Summary", "", *lines, "",
        "## NLU (held-out utterances, not used in training)", "", nlu_detail,
        "## RAG (retrieval + grounded answers + entitlements + abstention)", "", rag_detail,
        "## Guardrails", "", guard_detail,
    ])
    out = ROOT / "reports" / "eval_report.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport written to {out.relative_to(ROOT)}")
    if failures:
        print(f"FAILED thresholds: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
