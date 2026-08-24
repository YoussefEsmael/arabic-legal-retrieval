"""Agent graph behaviour, exercised with fakes instead of a live model.

The branches worth testing are decisions, not generations: does a greeting skip
retrieval, does weak evidence reach the refusal path, does a router failure fail
*safe*. All of that is deterministic and needs no LLM, so these run in
milliseconds and in CI.
"""

from dataclasses import dataclass, field

import pytest

from arabic_legal_rag.agent.graph import LegalAgent
from arabic_legal_rag.agent.guardrail import ConfidenceGate
from arabic_legal_rag.agent.nodes import gate_branch, refuse_node, route_branch, route_node
from arabic_legal_rag.agent.prompts import INSUFFICIENT_ANSWER
from arabic_legal_rag.config import GuardrailConfig
from arabic_legal_rag.llm import LLMError


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


@dataclass
class FakeChunk:
    text: str
    chunk_id: str = "c1"
    doc_id: str = "doc_1"
    law_name: str = "قانون تجريبي"

    def citation(self):
        return "قانون تجريبي — مادة 1"

    def embed_text(self):
        return self.text


@dataclass
class FakeHit:
    score: float
    chunk: FakeChunk = field(default_factory=lambda: FakeChunk("نص المادة"))
    score_type: str = "rerank"

    def to_dict(self):
        return {
            "chunk_id": self.chunk.chunk_id,
            "citation": self.chunk.citation(),
            "text": self.chunk.text,
            "score": self.score,
            "score_type": self.score_type,
            "dense_score": None,
            "bm25_score": None,
            "rerank_score": self.score,
            "arm_ranks": {},
        }


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.calls = 0

    def retrieve(self, query, top_k=None, override=None):
        self.calls += 1
        return self.hits


class FakeLLM:
    """Records calls; returns canned JSON for the router, canned text otherwise."""

    def __init__(self, route="retrieve", answer="إجابة مستندة إلى النصوص (المصدر 1)."):
        self.route = route
        self.answer = answer
        self.json_calls = 0
        self.text_calls = 0

    def generate_json(self, prompt, system=None, **kw):
        self.json_calls += 1
        return {"route": self.route, "reason": "test"}

    def generate(self, prompt, system=None, **kw):
        self.text_calls += 1
        from arabic_legal_rag.llm import LLMResponse

        return LLMResponse(text=self.answer, model="fake")


class ExplodingLLM(FakeLLM):
    def generate_json(self, prompt, system=None, **kw):
        raise LLMError("router unavailable")


def make_agent(hits, llm=None, threshold=1.0):
    return LegalAgent(
        retriever=FakeRetriever(hits),
        llm=llm or FakeLLM(),
        guardrail=GuardrailConfig(min_top_score=threshold),
    )


# --------------------------------------------------------------------------
# Routing
# --------------------------------------------------------------------------


def test_greeting_skips_the_llm_router_entirely():
    llm = FakeLLM()
    out = route_node({"query": "مرحبا", "trace": []}, llm=llm)
    assert out["route"] == "direct"
    assert llm.json_calls == 0, "a greeting should not cost a 7B forward pass"


def test_legal_question_goes_to_retrieval():
    out = route_node({"query": "متى تجب النفقة للزوجة؟", "trace": []}, llm=FakeLLM())
    assert out["route"] == "retrieve"


def test_router_failure_fails_safe_to_retrieval():
    """Answering a legal question with no evidence is the failure that matters."""
    out = route_node({"query": "سؤال قانوني", "trace": []}, llm=ExplodingLLM())
    assert out["route"] == "retrieve"
    assert "router failed" in out["route_reason"]


def test_unrecognised_route_defaults_to_retrieval():
    out = route_node({"query": "سؤال", "trace": []}, llm=FakeLLM(route="banana"))
    assert out["route"] == "retrieve"


def test_route_branch_maps_states():
    assert route_branch({"route": "retrieve"}) == "retrieve"
    assert route_branch({"route": "direct"}) == "direct"
    assert route_branch({}) == "direct"


# --------------------------------------------------------------------------
# Gate branch
# --------------------------------------------------------------------------


def test_gate_branch_routes_on_the_decision():
    gate = ConfidenceGate(GuardrailConfig(min_top_score=1.0))
    assert gate_branch({"gate": gate.evaluate([FakeHit(5.0)])}) == "generate"
    assert gate_branch({"gate": gate.evaluate([FakeHit(-2.0)])}) == "refuse"
    assert gate_branch({}) == "refuse", "missing gate must not fall through to answering"


def test_refusal_is_a_fixed_string_not_a_generation():
    """The refusal must not go through the model, or it will helpfully hallucinate."""
    out = refuse_node({"query": "س", "gate": None, "trace": []})
    assert out["answer"] == INSUFFICIENT_ANSWER
    assert out["sources"] == []
    assert out["refused"] is True


# --------------------------------------------------------------------------
# End-to-end through the compiled graph
# --------------------------------------------------------------------------


def test_confident_retrieval_produces_a_cited_answer():
    agent = make_agent([FakeHit(6.0), FakeHit(4.0)], threshold=1.0)
    result = agent.answer("متى تجب النفقة؟")
    assert not result.refused
    assert result.route == "retrieve"
    assert result.sources
    assert result.gate["passed"] is True


def test_weak_retrieval_triggers_refusal():
    agent = make_agent([FakeHit(-3.0)], threshold=1.0)
    result = agent.answer("ما تنص عليه المادة 900 من قانون الفضاء المصري؟")
    assert result.refused
    assert result.answer == INSUFFICIENT_ANSWER
    assert result.sources == []


def test_empty_retrieval_triggers_refusal():
    agent = make_agent([], threshold=1.0)
    result = agent.answer("سؤال بلا نتائج")
    assert result.refused
    assert result.gate["top_score"] is None


def test_direct_route_never_calls_the_retriever():
    retriever = FakeRetriever([FakeHit(9.0)])
    agent = LegalAgent(retriever=retriever, llm=FakeLLM(), guardrail=GuardrailConfig())
    result = agent.answer("مرحبا")
    assert result.route == "direct"
    assert retriever.calls == 0
    assert result.sources == []


def test_trace_records_every_node_visited():
    agent = make_agent([FakeHit(6.0)], threshold=1.0)
    nodes = [s["node"] for s in agent.answer("متى تجب النفقة؟").trace]
    assert nodes == ["route", "retrieve", "gate", "generate"]


def test_refusal_trace_shows_the_gate_reason():
    agent = make_agent([FakeHit(-5.0)], threshold=1.0)
    trace = agent.answer("سؤال خارج النطاق تماما").trace
    assert [s["node"] for s in trace] == ["route", "retrieve", "gate", "refuse"]
    gate_step = next(s for s in trace if s["node"] == "gate")
    assert gate_step["passed"] is False
    assert gate_step["reason"]


def test_threshold_change_flips_the_outcome():
    """Same evidence, different operating point — the gate is what decides."""
    hits = [FakeHit(2.0)]
    assert not make_agent(hits, threshold=1.0).answer("س").refused
    assert make_agent(hits, threshold=5.0).answer("س").refused


def test_result_serialises_for_logging():
    result = make_agent([FakeHit(6.0)], threshold=1.0).answer("سؤال")
    d = result.to_dict()
    assert set(d) >= {"query", "answer", "route", "refused", "gate", "sources", "trace"}


@pytest.mark.parametrize("query", ["", "   ", "؟"])
def test_degenerate_queries_do_not_crash(query):
    make_agent([FakeHit(1.0)], threshold=1.0).answer(query)
