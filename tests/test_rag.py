import pytest

from bankassist.config import Settings
from bankassist.llm.base import LLMResult
from bankassist.llm.mock_provider import MockProvider
from bankassist.rag.answerer import RAGAnswerer
from bankassist.rag.loader import load_knowledge_base
from bankassist.rag.retriever import HybridRetriever


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(load_knowledge_base(Settings().kb_dir))


def test_loader_reads_metadata():
    chunks = load_knowledge_base(Settings().kb_dir)
    fees = [c for c in chunks if c.doc_id == "CARD-FEES-001"]
    assert fees and all(c.audience == "public" and c.version == "3.2" for c in fees)


def test_retrieves_right_document(retriever):
    hits = retriever.search("foreign transaction fee", role="anonymous")
    assert hits[0].chunk.doc_id == "CARD-FEES-001"


def test_entitlements_enforced_before_ranking(retriever):
    query = "dispute escalation thresholds supervisor"
    customer_docs = {h.chunk.doc_id for h in retriever.search(query, role="customer", top_k=10)}
    employee_docs = {h.chunk.doc_id for h in retriever.search(query, role="employee", top_k=10)}
    assert "SOP-DISPUTE-901" not in customer_docs
    assert "SOP-DISPUTE-901" in employee_docs


def test_answer_has_valid_citation(retriever):
    rag = RAGAnswerer(retriever, MockProvider(), top_k=3, min_relevance=0.12)
    result = rag.answer("How long does a replacement card take?", role="anonymous")
    assert not result.abstained
    assert result.cited_doc_ids == ["CARD-LOST-002"]


def test_abstains_on_out_of_scope(retriever):
    rag = RAGAnswerer(retriever, MockProvider(), top_k=3, min_relevance=0.12)
    assert rag.answer("What is the weather in Paris tomorrow?", role="anonymous").abstained


class HallucinatingLLM:
    name = "fake"

    def complete(self, *, system, user):
        return LLMResult(text="Fees are zero for everyone [MADE-UP-999]", model="fake")

    def classify_intent(self, *, text, intents):
        return None


def test_rejects_answers_citing_unretrieved_documents(retriever):
    rag = RAGAnswerer(retriever, HallucinatingLLM(), top_k=3, min_relevance=0.12)
    result = rag.answer("What is the annual fee on the platinum card?", role="anonymous")
    assert result.abstained and result.reason == "invalid_citations"
