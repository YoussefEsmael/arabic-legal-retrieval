"""Agent steps as pure functions.

Each node takes the agent state and returns the fields it changed. They are
written framework-free on purpose: the routing rule, the gate and the grounded
generation are the parts worth testing, and they should be testable without
standing up a graph runtime. ``graph.py`` wires exactly these functions into
LangGraph — there is no second implementation to drift out of sync.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from ..llm import LLMError, OllamaLLM
from ..retrieval.retriever import Retriever
from .guardrail import ConfidenceGate
from .prompts import (
    ANSWER_PROMPT,
    ANSWER_SYSTEM,
    DIRECT_SYSTEM,
    INSUFFICIENT_ANSWER,
    ROUTER_PROMPT,
    ROUTER_SYSTEM,
    format_contexts,
)


def _trace(state: dict, node: str, **fields: Any) -> dict:
    entry = {"node": node, **fields}
    return {"trace": state.get("trace", []) + [entry]}


# --------------------------------------------------------------------------
# 1. Route
# --------------------------------------------------------------------------

#: Queries matching these need no LLM call to classify. Routing a greeting
#: through a 7B model costs ~1.5s on this hardware for a decision a substring
#: check makes correctly, and the LLM router is the single most latency-visible
#: step in the demo.
_DIRECT_PATTERNS = (
    "مرحبا", "السلام عليكم", "اهلا", "أهلا", "شكرا", "شكراً",
    "من انت", "من أنت", "ما هي قدراتك", "ماذا تستطيع", "كيف تعمل",
    "hello", "hi ", "thanks", "who are you",
)


def route_node(state: dict, llm: OllamaLLM) -> dict:
    query = state["query"].strip()
    t0 = time.time()

    lowered = query.lower()
    if len(query) < 60 and any(p in lowered for p in _DIRECT_PATTERNS):
        return {
            "route": "direct",
            "route_reason": "matched a greeting/meta pattern",
            **_trace(state, "route", route="direct", method="pattern",
                     latency_s=round(time.time() - t0, 3)),
        }

    try:
        payload = llm.generate_json(
            ROUTER_PROMPT.format(query=query), system=ROUTER_SYSTEM, max_tokens=150
        )
        route = str(payload.get("route", "retrieve")).strip().lower()
        reason = str(payload.get("reason", ""))[:200]
        if route not in ("retrieve", "direct"):
            route, reason = "retrieve", f"unrecognised route {route!r}, defaulting"
    except LLMError as exc:
        # Failing open to retrieval is the safe default: answering a legal
        # question without evidence is the failure mode that matters.
        route, reason = "retrieve", f"router failed ({exc}), defaulting to retrieve"

    return {
        "route": route,
        "route_reason": reason,
        **_trace(state, "route", route=route, method="llm", reason=reason,
                 latency_s=round(time.time() - t0, 3)),
    }


# --------------------------------------------------------------------------
# 2. Retrieve (the tool)
# --------------------------------------------------------------------------


def retrieve_node(state: dict, retriever: Retriever) -> dict:
    t0 = time.time()
    hits = retriever.retrieve(state["query"])
    return {
        "hits": hits,
        **_trace(
            state,
            "retrieve",
            n_hits=len(hits),
            top_score=float(hits[0].score) if hits else None,
            score_type=hits[0].score_type if hits else None,
            citations=[h.chunk.citation() for h in hits[:5]],
            latency_s=round(time.time() - t0, 3),
        ),
    }


# --------------------------------------------------------------------------
# 3. Confidence gate
# --------------------------------------------------------------------------


def gate_node(state: dict, gate: ConfidenceGate) -> dict:
    decision = gate.evaluate(state.get("hits") or [])
    return {
        "gate": decision,
        **_trace(state, "gate", **decision.to_dict()),
    }


# --------------------------------------------------------------------------
# 4. Generate
# --------------------------------------------------------------------------


def generate_node(state: dict, llm: OllamaLLM, max_contexts: int = 5) -> dict:
    t0 = time.time()
    hits = (state.get("hits") or [])[:max_contexts]
    try:
        resp = llm.generate(
            ANSWER_PROMPT.format(
                contexts=format_contexts(hits), question=state["query"]
            ),
            system=ANSWER_SYSTEM,
            max_tokens=800,
        )
        answer = resp.text.strip()
        latency = resp.latency_s
    except LLMError as exc:
        answer = f"تعذّر توليد الإجابة: {exc}"
        latency = time.time() - t0

    return {
        "answer": answer,
        "sources": [h.to_dict() for h in hits],
        **_trace(state, "generate", n_contexts=len(hits),
                 latency_s=round(latency, 3)),
    }


def direct_node(state: dict, llm: OllamaLLM) -> dict:
    t0 = time.time()
    try:
        resp = llm.generate(state["query"], system=DIRECT_SYSTEM, max_tokens=300)
        answer, latency = resp.text.strip(), resp.latency_s
    except LLMError as exc:
        answer, latency = f"تعذّر الرد: {exc}", time.time() - t0
    return {
        "answer": answer,
        "sources": [],
        **_trace(state, "direct", latency_s=round(latency, 3)),
    }


def refuse_node(state: dict) -> dict:
    """The guardrail's output path. No LLM call — deliberately.

    Letting the model phrase its own refusal invites it to be helpful and slip
    in a remembered fact about Egyptian law, which is exactly the hallucination
    the gate just fired to prevent. A fixed string cannot do that.
    """
    gate = state.get("gate")
    return {
        "answer": INSUFFICIENT_ANSWER,
        "sources": [],
        "refused": True,
        **_trace(state, "refuse", reason=gate.reason if gate else "no gate decision"),
    }


# --------------------------------------------------------------------------
# Routing predicates
# --------------------------------------------------------------------------


def route_branch(state: dict) -> str:
    return "retrieve" if state.get("route") == "retrieve" else "direct"


def gate_branch(state: dict) -> str:
    gate = state.get("gate")
    return "generate" if gate is not None and gate.passed else "refuse"


def bind(fn: Callable, **deps: Any) -> Callable[[dict], dict]:
    """Partially apply a node's dependencies, leaving a ``state -> dict`` callable."""
    return lambda state: fn(state, **deps)
