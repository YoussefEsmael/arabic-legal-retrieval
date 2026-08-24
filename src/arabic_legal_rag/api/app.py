"""HTTP service for the Arabic legal RAG pipeline.

    uvicorn arabic_legal_rag.api.app:app --host 0.0.0.0 --port 8000

Endpoints:

    GET  /                 minimal web client
    POST /query            answer a question, JSON in and out
    POST /query/stream     the same, streamed as server-sent events
    GET  /health           liveness — is the process up
    GET  /readyz           readiness — are the models loaded
    GET  /config           the running configuration and its measured accuracy
    GET  /docs             OpenAPI

## Two things this design takes seriously

**Readiness is separate from liveness.** Loading the embedder, cross-encoder and
generator takes ~23 seconds. Measured, a cold first request costs **47.8s against
14.5s steady state**, so the models are warmed at startup and ``/readyz`` stays
false until they are resident. That is what lets an orchestrator hold traffic back
instead of handing the first visitor a 48-second wait.

**The API reports its own accuracy.** ``/config`` returns the measured retrieval
and faithfulness figures along with the caveats. A retrieval service that will not
say how often it is wrong is asking to be trusted rather than evaluated.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

from .. import config as C
from .schemas import (
    ConfigResponse,
    GateDecision,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReadyResponse,
    Source,
)

VERSION = "1.0.0"

#: Measured on 197 held-out questions; see reports/ for the derivations. Kept
#: beside the service so the numbers ship with the running system.
MEASURED = {
    "eval_questions": 197,
    "legal_domains": 8,
    "recall_at_1": 0.766,
    "recall_at_5": 0.898,
    "mrr_at_10": 0.820,
    "faithfulness_mean": 0.845,
    "fully_grounded_share": 0.561,
    "gate_sensitivity": 0.954,
    "gate_specificity": 1.0,
    "note": "recall figures are for the served configuration (15-candidate "
            "pool). The evaluation configuration (30 candidates) scores 0.782 "
            "recall@1.",
}

CAVEATS = [
    "Roughly one claim in six in the generated prose is unsupported by the "
    "cited text — trust the citations over the wording.",
    "The correct article is ranked first ~77% of the time and appears among the "
    "5 citations ~90% of the time; ~10% of the time it is absent entirely.",
    "Gate specificity is 100% against 42 verified out-of-scope questions. An "
    "earlier threshold scored 100% against 8 easy ones and only 61.9% against "
    "these.",
    "Half the evaluation questions were drafted by an LLM from verified article "
    "text, then filtered for lexical leakage.",
    "This is not legal advice.",
]

_state: dict = {"agent": None, "ready": False, "warmup_seconds": None,
                "loaded": [], "error": None}


def _build_agent() -> None:
    """Load models once, at startup, off the request path."""
    from ..agent.graph import LegalAgent

    t0 = time.perf_counter()
    try:
        agent = LegalAgent.from_config(C.DEMO, embed_device="cpu")
        info = agent.warmup()
        _state["agent"] = agent
        _state["loaded"] = info.get("loaded", [])
        _state["warmup_seconds"] = round(time.perf_counter() - t0, 1)
        _state["ready"] = True
    except Exception as exc:  # noqa: BLE001 - surfaced through /readyz
        # A failed load must leave the process alive and *explain itself* on
        # /readyz. Crashing the container turns a missing index into an opaque
        # restart loop.
        _state["error"] = f"{type(exc).__name__}: {exc}"
        _state["ready"] = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.get_event_loop().run_in_executor(None, _build_agent)
    yield
    _state["agent"] = None


app = FastAPI(
    title="Arabic Legal RAG",
    version=VERSION,
    description=(
        "Retrieval over a corpus of Egyptian legal texts, with a calibrated "
        "confidence gate. Every answer is grounded in verbatim corpus text and "
        "returns its citations and their retrieval scores.\n\n"
        "`/config` reports the measured accuracy of this deployment."
    ),
    lifespan=lifespan,
)


def _agent():
    if not _state["ready"]:
        raise HTTPException(
            status_code=503,
            detail=_state["error"] or "models are still loading; poll /readyz",
        )
    return _state["agent"]


def _to_sources(raw: list[dict], limit: int | None) -> list[Source]:
    out = []
    for i, s in enumerate(raw[: limit or len(raw)], start=1):
        out.append(Source(
            citation=s.get("citation", ""),
            text=s.get("text", ""),
            rank=i,
            score=float(s.get("score", 0.0)),
            dense_score=s.get("dense_score"),
            bm25_score=s.get("bm25_score"),
            is_current_edition=s.get("is_current_edition"),
        ))
    return out


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness. Answers as soon as the process is up, models or not."""
    return HealthResponse(status="ok", version=VERSION)


@app.get("/readyz", response_model=ReadyResponse, tags=["ops"])
def readyz() -> ReadyResponse:
    """Readiness. False until the models are resident and a query would succeed."""
    return ReadyResponse(
        ready=bool(_state["ready"]),
        models_loaded=list(_state["loaded"]),
        warmup_seconds=_state["warmup_seconds"],
        detail=_state["error"],
    )


@app.get("/config", response_model=ConfigResponse, tags=["ops"])
def get_config() -> ConfigResponse:
    """What is deployed, and how well it is known to work."""
    cfg = C.DEMO
    return ConfigResponse(
        config_name=cfg.name,
        embed_model=cfg.embed_model,
        rerank_model=cfg.rerank_model,
        gen_model=cfg.gen_model,
        rerank_candidates=cfg.retrieval.rerank_candidates,
        gate_threshold=cfg.guardrail.min_top_score,
        measured=MEASURED,
        caveats=CAVEATS,
    )


@app.post("/query", response_model=QueryResponse, tags=["retrieval"])
def query(req: QueryRequest) -> QueryResponse:
    """Answer a question. Blocks until the full answer is generated (~16s).

    Use `/query/stream` for anything user-facing: the citations resolve at ~5s
    and the first words at ~11s, so a blocking call spends most of its time with
    the answer already partly known.
    """
    agent = _agent()
    result = agent.answer(req.question)
    gate = result.gate or {}
    return QueryResponse(
        question=req.question,
        answer=result.answer,
        refused=result.refused,
        route=result.route,
        sources=_to_sources(result.sources, req.top_k),
        gate=GateDecision(
            answered=not result.refused,
            top_score=gate.get("top_score"),
            threshold=C.DEMO.guardrail.min_top_score,
            reason=gate.get("reason"),
        ),
        latency_s=round(result.latency_s, 2),
    )


@app.post("/query/stream", tags=["retrieval"])
async def query_stream(req: QueryRequest):
    """Server-sent events: `status`, `sources`, `token`, `done`.

    Streaming makes nothing faster — the same work happens. It makes the wait
    legible: citations at ~5s, first words at ~11s, instead of 16s of blank
    screen. Prefill of the ~2,000-token context still gates the first token.
    """
    agent = _agent()
    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def produce() -> None:
        try:
            for kind, payload in agent.answer_stream(req.question):
                if kind == "sources":
                    payload = [s.model_dump() for s in _to_sources(payload, req.top_k)]
                elif kind == "done":
                    payload = payload.to_dict()
                loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))
        except Exception as exc:  # noqa: BLE001 - reported as an SSE event
            loop.call_soon_threadsafe(
                queue.put_nowait, ("error", f"{type(exc).__name__}: {exc}")
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    async def events():
        loop.run_in_executor(None, produce)
        while True:
            item = await queue.get()
            if item is None:
                break
            kind, payload = item
            yield f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        # Without this, a reverse proxy will buffer the stream and deliver it
        # all at once — which silently undoes the only thing streaming buys.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    page = Path(__file__).parent / "static" / "index.html"
    if not page.exists():
        return "<h1>Arabic Legal RAG</h1><p>See <a href='/docs'>/docs</a>.</p>"
    return page.read_text(encoding="utf-8")
