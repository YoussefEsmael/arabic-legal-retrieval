"""HTTP contract tests.

These run with a stub agent and no models, GPU or Ollama — the API's contract is
independent of whether a 2.3GB cross-encoder happens to be resident, and a test
suite that needs a GPU is a test suite that stops being run.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from arabic_legal_rag import config as C  # noqa: E402
from arabic_legal_rag.api import app as api  # noqa: E402


class StubResult:
    def __init__(self, refused=False):
        self.query = "س"
        self.answer = "لا أستطيع الإجابة" if refused else "الإجابة من النص."
        self.route = "retrieve"
        self.refused = refused
        self.gate = {"top_score": -9.9 if refused else 4.2, "reason": None}
        self.latency_s = 1.234
        self.sources = [] if refused else [
            {"citation": "قانون العقوبات — مادة 314", "text": "نص المادة",
             "score": 4.2, "dense_score": 0.81, "bm25_score": 12.5,
             "is_current_edition": None},
            {"citation": "قانون المرافعات — مادة 317", "text": "نص آخر",
             "score": 1.1, "dense_score": 0.63, "bm25_score": 4.0,
             "is_current_edition": True},
        ]

    def to_dict(self):
        return {"answer": self.answer, "refused": self.refused,
                "gate": self.gate, "latency_s": self.latency_s}


class StubAgent:
    def __init__(self, refused=False):
        self.refused = refused

    def answer(self, q):
        return StubResult(self.refused)

    def answer_stream(self, q):
        r = StubResult(self.refused)
        yield "status", "retrieve"
        yield "sources", r.sources
        for tok in ("الإجابة ", "من ", "النص."):
            yield "token", tok
        yield "done", r


@pytest.fixture
def client(monkeypatch):
    api._state.update(agent=StubAgent(), ready=True, loaded=["embedder"],
                      warmup_seconds=1.0, error=None)
    # lifespan is skipped so the real models are never loaded
    with TestClient(api.app) as c:
        api._state.update(agent=StubAgent(), ready=True, loaded=["embedder"],
                          warmup_seconds=1.0, error=None)
        yield c


# --- ops -------------------------------------------------------------------

def test_health_is_liveness_only(client):
    """Answers even when models are absent — that is the point of /health."""
    api._state.update(ready=False, agent=None)
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_readyz_reports_not_ready_before_models_load(client):
    api._state.update(ready=False, agent=None, error=None)
    body = client.get("/readyz").json()
    assert body["ready"] is False


def test_query_returns_503_while_loading_not_500(client):
    """A cold service must say 'try later', not 'something broke'."""
    api._state.update(ready=False, agent=None, error=None)
    r = client.post("/query", json={"question": "ما هي عقوبة السرقة؟"})
    assert r.status_code == 503


def test_readyz_surfaces_load_failure_instead_of_crashing(client):
    api._state.update(ready=False, agent=None, error="RuntimeError: no index")
    body = client.get("/readyz").json()
    assert body["ready"] is False
    assert "no index" in body["detail"]


def test_config_reports_measured_accuracy_and_caveats(client):
    body = client.get("/config").json()
    assert body["rerank_model"] == C.DEMO.rerank_model
    assert body["gate_threshold"] == C.DEMO.guardrail.min_top_score
    assert 0 < body["measured"]["recall_at_1"] <= 1
    assert any("legal advice" in c for c in body["caveats"])


# --- query -----------------------------------------------------------------

def test_query_returns_answer_with_sources_and_gate(client):
    r = client.post("/query", json={"question": "ما هي عقوبة السرقة بالإكراه؟"})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False
    assert len(body["sources"]) == 2
    assert body["sources"][0]["rank"] == 1
    assert body["gate"]["answered"] is True
    assert body["gate"]["threshold"] == C.DEMO.guardrail.min_top_score


def test_per_arm_scores_are_exposed(client):
    """A ranking nobody can inspect is a ranking nobody can check."""
    s = client.post("/query", json={"question": "سؤال"}).json()["sources"][0]
    assert s["dense_score"] is not None and s["bm25_score"] is not None


def test_edition_status_distinguishes_unknown_from_superseded(client):
    """None means 'the corpus does not say', which is not the same as False."""
    srcs = client.post("/query", json={"question": "سؤال"}).json()["sources"]
    assert srcs[0]["is_current_edition"] is None
    assert srcs[1]["is_current_edition"] is True


def test_refusal_is_reported_as_success_not_error(client):
    """Refusing is correct behaviour, so it is a 200 with refused=true."""
    api._state["agent"] = StubAgent(refused=True)
    body = client.post("/query", json={"question": "سؤال خارج النطاق"}).json()
    assert body["refused"] is True
    assert body["gate"]["answered"] is False
    assert body["sources"] == []


def test_top_k_limits_citations(client):
    body = client.post("/query", json={"question": "سؤال", "top_k": 1}).json()
    assert len(body["sources"]) == 1


def test_short_question_is_rejected_by_validation(client):
    assert client.post("/query", json={"question": "ا"}).status_code == 422


def test_missing_question_is_rejected(client):
    assert client.post("/query", json={}).status_code == 422


# --- streaming -------------------------------------------------------------

def test_stream_emits_sources_before_tokens(client):
    """The whole point of streaming here: citations resolve long before prose."""
    with client.stream("POST", "/query/stream",
                       json={"question": "ما هي عقوبة السرقة؟"}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())
    kinds = [ln.split("event: ")[1] for ln in body.splitlines()
             if ln.startswith("event: ")]
    assert kinds.index("sources") < kinds.index("token")
    assert kinds[-1] == "done"


def test_stream_sources_carry_the_same_shape_as_the_json_endpoint(client):
    with client.stream("POST", "/query/stream", json={"question": "سؤال"}) as r:
        body = "".join(r.iter_text())
    frame = [f for f in body.split("\n\n") if f.startswith("event: sources")][0]
    payload = json.loads(frame.split("data: ", 1)[1])
    assert payload[0]["citation"] and payload[0]["rank"] == 1


def test_stream_disables_proxy_buffering(client):
    """Without this header a reverse proxy buffers the stream and delivers it
    all at once, undoing the only thing streaming buys."""
    with client.stream("POST", "/query/stream", json={"question": "سؤال"}) as r:
        assert r.headers.get("x-accel-buffering") == "no"
        r.read()


# --- docs ------------------------------------------------------------------

def test_openapi_documents_the_endpoints(client):
    spec = client.get("/openapi.json").json()
    for path in ("/query", "/query/stream", "/health", "/readyz", "/config"):
        assert path in spec["paths"]


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
