"""Intent classification: a classic ML model first, an LLM only as a fallback.

Why ML first? In a bank, intent detection drives which deterministic flow runs.
A TF-IDF + logistic regression model is fast (sub-millisecond), cheap (no API
call), explainable (feature weights), reproducible (same input, same output)
and easy to validate for model risk review. The LLM is used only when the
classifier is unsure, so most traffic never needs a model call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union


@dataclass
class IntentPrediction:
    intent: str
    confidence: float
    ranking: list[tuple[str, float]] = field(default_factory=list)
    source: str = "ml"          # "ml" or "llm"
    ambiguous: bool = False


@dataclass(frozen=True)
class IntentCatalog:
    """Intent names, human-friendly labels, descriptions and training utterances."""

    examples: dict[str, list[str]]
    labels: dict[str, str]
    descriptions: dict[str, str]

    @classmethod
    def from_file(cls, path: Path) -> IntentCatalog:
        data = json.loads(path.read_text(encoding="utf-8"))
        intents = data["intents"]
        return cls(
            examples={i["name"]: i["utterances"] for i in intents},
            labels={i["name"]: i["label"] for i in intents},
            descriptions={i["name"]: i["description"] for i in intents},
        )


class IntentClassifier:
    def __init__(self, examples: dict[str, list[str]]):
        texts = [u for utterances in examples.values() for u in utterances]
        targets = [name for name, utterances in examples.items() for _ in utterances]
        features = make_union(
            # word n-grams capture phrases ("block my card")
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
            # character n-grams make the model robust to typos ("blok my crad")
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        )
        self.pipeline = make_pipeline(
            features, LogisticRegression(max_iter=3000, alpha=0.1, class_weight="balanced")
        )
        self.pipeline.fit(texts, targets)
        self.classes: list[str] = list(self.pipeline.classes_)

    def predict(self, text: str, ambiguity_margin: float = 0.05) -> IntentPrediction:
        probs = self.pipeline.predict_proba([text])[0]
        order = np.argsort(probs)[::-1]
        ranking = [(self.classes[i], float(probs[i])) for i in order[:3]]
        top_intent, top_conf = ranking[0]
        second_conf = ranking[1][1] if len(ranking) > 1 else 0.0
        return IntentPrediction(
            intent=top_intent,
            confidence=top_conf,
            ranking=ranking,
            ambiguous=(top_conf - second_conf) < ambiguity_margin,
        )
