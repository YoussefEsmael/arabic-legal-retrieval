"""Request/response models for the HTTP API.

These are the API's contract, so they are deliberately explicit: every field a
caller receives is declared, described, and given an example. The OpenAPI schema
generated from this module is a large part of what the service *is* — a reviewer
who never runs a query should still be able to read `/docs` and understand what
the system claims and how confident it is.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="A question about Egyptian law, in Arabic.",
        examples=["ما هي عقوبة السرقة بالإكراه؟"],
    )
    top_k: int | None = Field(
        None, ge=1, le=10,
        description="Citations to return. Defaults to the shipped configuration "
                    "(5). Raising it does not retrieve more, it only shows more "
                    "of what was already ranked.",
    )


class Source(BaseModel):
    """One cited chunk, with the scores that put it where it is.

    The per-arm scores are exposed on purpose. A retrieval system that shows only
    its final ranking is unfalsifiable from the outside; showing the dense and
    lexical scores separately lets a caller see *why* a passage ranked, and
    notice when the two arms disagree.
    """

    citation: str = Field(..., description="Law, section path and article number.")
    text: str = Field(..., description="Verbatim corpus text. Never generated.")
    rank: int
    score: float = Field(..., description="Cross-encoder relevance logit.")
    dense_score: float | None = Field(None, description="bge-m3 cosine similarity.")
    bm25_score: float | None = Field(None, description="Lexical score, lemmatised.")
    is_current_edition: bool | None = Field(
        None,
        description="Whether this is the edition in force. None when the corpus "
                    "carries no amendment evidence for that law, which is the "
                    "honest answer more often than not.",
    )


class GateDecision(BaseModel):
    """Why the system answered or refused."""

    answered: bool
    top_score: float | None = Field(
        None, description="Highest cross-encoder logit over the retrieved set."
    )
    threshold: float = Field(
        ..., description="Calibrated cut-off. Below it, the system refuses."
    )
    reason: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str = Field(
        ...,
        description="Generated Arabic answer, or a fixed refusal string. The "
                    "refusal is a constant, never model output — asking a model "
                    "to phrase its own refusal invites it to be helpful and "
                    "supply a remembered fact instead.",
    )
    refused: bool
    route: str = Field(..., description="`retrieve` or `direct`.")
    sources: list[Source]
    gate: GateDecision
    latency_s: float


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    version: str


class ReadyResponse(BaseModel):
    """Readiness is not liveness.

    The process answers `/health` as soon as it binds a port, but it cannot serve
    a query until the embedder, cross-encoder and generator are resident — about
    23 seconds. Reporting those separately is what lets an orchestrator wait for
    the model load instead of routing traffic into a 48-second first request.
    """

    ready: bool
    models_loaded: list[str]
    warmup_seconds: float | None = None
    detail: str | None = None


class ConfigResponse(BaseModel):
    """What this deployment is, and how well it is known to work.

    The service reports its own measured performance so the numbers travel with
    the running system rather than living only in a README that may describe a
    different commit.
    """

    config_name: str
    embed_model: str
    rerank_model: str
    gen_model: str
    rerank_candidates: int
    gate_threshold: float
    measured: dict = Field(
        ...,
        description="Retrieval and answer quality measured on 197 held-out "
                    "questions across 8 legal domains.",
    )
    caveats: list[str]
