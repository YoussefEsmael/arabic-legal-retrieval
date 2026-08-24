"""Streaming and warm-up: the interactive path must match the measured one.

``answer()`` is what the eval scores; ``answer_stream()`` is what a user meets.
If they can diverge, the README describes a system nobody actually runs — so the
contract asserted here is that streaming changes *when* things appear, never
*what* they are.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from arabic_legal_rag import config as C
from arabic_legal_rag.agent.graph import LegalAgent


@dataclass
class FakeChunk:
    text: str = "نص المادة القانونية للاختبار"
    chunk_id: str = "c1"
    doc_id: str = "d1"
    n_tokens: int = 40

    def citation(self):
        return "قانون العقوبات — مادة 1"

    def embed_text(self, contextual: bool = False):
        return self.text


@dataclass
class FakeHit:
    chunk: FakeChunk
    position: int = 0
    score: float = 5.0
    score_type: str = "rerank"
    dense_score: float | None = 0.5
    bm25_score: float | None = 0.5
    rerank_score: float | None = 5.0
    arm_ranks: dict = None

    def to_dict(self):
        return {
            "chunk_id": self.chunk.chunk_id, "citation": self.chunk.citation(),
            "text": self.chunk.text, "score": self.score,
            "score_type": self.score_type, "dense_score": self.dense_score,
            "bm25_score": self.bm25_score, "arm_ranks": self.arm_ranks or {},
        }


class FakeRetriever:
    def __init__(self):
        self.cfg = C.RetrievalConfig()
        self.calls = 0

    def retrieve(self, query, top_k=None, **kw):
        self.calls += 1
        return [FakeHit(FakeChunk())]


class FakeLLM:
    """Router answers 'retrieve'; generation yields three tokens."""

    model = "fake"

    def __init__(self):
        self.stream_calls = 0

    def generate(self, prompt, system=None, **kw):
        @dataclass
        class R:
            text: str = '{"route": "retrieve", "reason": "سؤال قانوني"}'
            latency_s: float = 0.01
            prompt_tokens: int = 10
            completion_tokens: int = 5
        return R()

    def generate_json(self, *a, **k):
        return {"route": "retrieve", "reason": "سؤال قانوني"}

    def stream(self, prompt, system=None, **kw):
        self.stream_calls += 1
        yield from ("الإجابة ", "على ", "السؤال")


def make_agent():
    agent = LegalAgent.__new__(LegalAgent)
    agent.retriever = FakeRetriever()
    agent.llm = FakeLLM()
    from arabic_legal_rag.agent.guardrail import ConfidenceGate

    agent.gate = ConfidenceGate(C.GuardrailConfig())
    agent.app = None  # graph unused by the streaming path
    return agent


def test_stream_emits_sources_before_any_answer_token():
    """The whole point: evidence appears while the answer is still being written."""
    agent = make_agent()
    kinds = [k for k, _ in agent.answer_stream("ما هي عقوبة السرقة؟")]
    assert "sources" in kinds and "token" in kinds
    assert kinds.index("sources") < kinds.index("token")


def test_stream_ends_with_a_complete_result():
    agent = make_agent()
    events = list(agent.answer_stream("ما هي عقوبة السرقة؟"))
    kind, result = events[-1]
    assert kind == "done"
    assert result.answer == "الإجابة على السؤال"
    assert result.sources and result.route == "retrieve"
    # >= 0 rather than > 0: with in-memory fakes the whole run can
    # complete inside one clock tick. The claim is that it is populated.
    assert result.latency_s >= 0


def test_streamed_tokens_concatenate_to_the_final_answer():
    """A UI that renders tokens must end up showing exactly the stored answer."""
    agent = make_agent()
    parts, result = [], None
    for kind, payload in agent.answer_stream("ما هي عقوبة السرقة؟"):
        if kind == "token":
            parts.append(payload)
        elif kind == "done":
            result = payload
    assert "".join(parts).strip() == result.answer


def test_retrieval_runs_exactly_once():
    """Regression: a speculative-retrieval experiment could double the work."""
    agent = make_agent()
    list(agent.answer_stream("ما هي عقوبة السرقة؟"))
    assert agent.retriever.calls == 1


def test_warmup_loads_models_and_reports_them():
    """Warming via a greeting does not touch the reranker — the penalty just
    moves to the first real query. Models are exercised directly instead."""
    calls = []

    class Emb:
        def encode_query(self, t):
            calls.append("embedder")

    class RR:
        def score(self, q, ps):
            calls.append("reranker")
            return [0.0] * len(ps)

    agent = make_agent()
    agent.retriever.embedder = Emb()
    agent.retriever.reranker = RR()
    info = agent.warmup()

    assert "embedder" in info["loaded"]
    assert "reranker" in info["loaded"], "the 29.7s first-query cost must be paid here"
    assert "llm" in info["loaded"]
    assert info["seconds"] >= 0


def test_warmup_survives_an_unavailable_model():
    """A demo must still start if Ollama is down; it just answers worse."""
    class Boom:
        def encode_query(self, t):
            raise RuntimeError("no model")

    agent = make_agent()
    agent.retriever.embedder = Boom()
    agent.retriever.reranker = Boom()
    info = agent.warmup()
    assert "embedder" not in info["loaded"]
