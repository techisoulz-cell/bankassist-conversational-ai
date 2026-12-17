"""Entitlement-aware hybrid retrieval: BM25 keyword search + TF-IDF vector search,
merged with Reciprocal Rank Fusion (RRF).

* Entitlements are enforced BEFORE ranking: a customer can never retrieve an
  employee-only SOP, so it can never leak through the prompt.
* BM25 catches exact terms (fee names, "APR", "chargeback"); the vector side
  catches paraphrases. RRF merges the two rankings without needing to calibrate
  their very different score scales.
* The TF-IDF vectoriser stands in for a neural embedding model so the project
  runs offline. In production you would swap in an embedding model (for example
  Voyage AI) and a vector store (pgvector / OpenSearch) behind the same interface.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from bankassist.rag.loader import Chunk

AUDIENCE_ACCESS: dict[str, set[str]] = {
    "anonymous": {"public"},
    "customer": {"public", "customer"},
    "employee": {"public", "customer", "employee"},
}

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "do", "does", "i", "my", "me", "you", "your", "what", "how", "can", "to",
    "of", "for", "on", "in", "it", "if", "and", "or", "be", "will", "there", "this", "that", "with", "when",
    "we", "our", "us", "at", "by", "about", "have", "has", "any",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25, written out explicitly so every scoring step is inspectable."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(doc) for doc in documents]
        self.lengths = [len(doc) for doc in documents]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df: Counter[str] = Counter()
        for doc in documents:
            df.update(set(doc))
        n = len(documents)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def score(self, query: list[str], index: int) -> float:
        doc, length = self.docs[index], self.lengths[index]
        total = 0.0
        for term in query:
            tf = doc.get(term, 0)
            if not tf:
                continue
            norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            total += self.idf.get(term, 0.0) * norm
        return total


@dataclass
class RetrievedChunk:
    chunk: Chunk
    rrf_score: float
    bm25_score: float
    vector_score: float     # cosine similarity, used as the relevance gate


class HybridRetriever:
    RRF_K = 60

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25([tokenize(c.text) for c in chunks])
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, role: str, top_k: int = 3) -> list[RetrievedChunk]:
        allowed_audiences = AUDIENCE_ACCESS.get(role, {"public"})
        allowed = [i for i, c in enumerate(self.chunks) if c.audience in allowed_audiences]
        if not allowed:
            return []

        query_tokens = tokenize(query)
        bm25_scores = {i: self.bm25.score(query_tokens, i) for i in allowed}
        vec_scores_all = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        vec_scores = {i: float(vec_scores_all[i]) for i in allowed}

        bm25_rank = {i: r for r, i in enumerate(sorted(allowed, key=lambda i: -bm25_scores[i]), start=1)}
        vec_rank = {i: r for r, i in enumerate(sorted(allowed, key=lambda i: -vec_scores[i]), start=1)}
        fused = {i: 1 / (self.RRF_K + bm25_rank[i]) + 1 / (self.RRF_K + vec_rank[i]) for i in allowed}

        best = sorted(allowed, key=lambda i: -fused[i])[:top_k]
        return [
            RetrievedChunk(self.chunks[i], fused[i], bm25_scores[i], vec_scores[i])
            for i in best
            if bm25_scores[i] > 0 or vec_scores[i] > 0
        ]


def max_relevance(hits: list[RetrievedChunk]) -> float:
    return float(np.max([h.vector_score for h in hits])) if hits else 0.0
