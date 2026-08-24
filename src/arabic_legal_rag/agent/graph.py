"""LangGraph composition of the agent, plus the ``LegalAgent`` facade.

    query ──▶ route ──┬─▶ direct ─────────────────────────▶ end
                      └─▶ retrieve ──▶ gate ──┬─▶ generate ─▶ end
                                              └─▶ refuse ───▶ end

Two conditional edges carry the whole design: the first is the agent deciding
whether it needs its retrieval tool at all, the second is the guardrail deciding
whether the evidence justifies an answer. Everything else is plumbing.

Every run returns a full trace — which branch was taken, what was retrieved,
what the gate scored and why — because "why did it answer that way" is the
question an auditor of a legal system will actually ask, and a system that
cannot answer it is not deployable regardless of its recall.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from .. import config as C
from ..llm import OllamaLLM, get_llm
from ..retrieval.retriever import Retriever
from .guardrail import ConfidenceGate, GateDecision
from .nodes import (
    bind,
    direct_node,
    gate_branch,
    gate_node,
    generate_node,
    refuse_node,
    retrieve_node,
    route_branch,
    route_node,
)


def _last_write(_current: Any, new: Any) -> Any:
    return new


class AgentState(TypedDict, total=False):
    query: str
    route: str
    route_reason: str
    hits: list
    gate: GateDecision
    answer: str
    sources: list[dict]
    refused: bool
    trace: Annotated[list[dict], _last_write]


@dataclass
class AgentResult:
    query: str
    answer: str
    route: str
    refused: bool
    sources: list[dict] = field(default_factory=list)
    gate: dict | None = None
    trace: list[dict] = field(default_factory=list)
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "answer": self.answer,
            "route": self.route,
            "refused": self.refused,
            "gate": self.gate,
            "sources": self.sources,
            "trace": self.trace,
            "latency_s": round(self.latency_s, 3),
        }


def build_graph(retriever: Retriever, llm: OllamaLLM, gate: ConfidenceGate):
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(AgentState)
    builder.add_node("route", bind(route_node, llm=llm))
    builder.add_node("retrieve", bind(retrieve_node, retriever=retriever))
    builder.add_node("gate", bind(gate_node, gate=gate))
    builder.add_node("generate", bind(generate_node, llm=llm))
    builder.add_node("direct", bind(direct_node, llm=llm))
    builder.add_node("refuse", refuse_node)

    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route", route_branch, {"retrieve": "retrieve", "direct": "direct"}
    )
    builder.add_edge("retrieve", "gate")
    builder.add_conditional_edges(
        "gate", gate_branch, {"generate": "generate", "refuse": "refuse"}
    )
    builder.add_edge("generate", END)
    builder.add_edge("direct", END)
    builder.add_edge("refuse", END)

    return builder.compile()


class LegalAgent:
    """The end-to-end system. This is what the eval and the UI both call."""

    def __init__(
        self,
        retriever: Retriever,
        llm: OllamaLLM | None = None,
        guardrail: C.GuardrailConfig | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm or get_llm()
        self.gate = ConfidenceGate(guardrail)
        self.app = build_graph(self.retriever, self.llm, self.gate)

    def warmup(self) -> dict:
        """Load every lazily-initialised model before the first real query.

        Without this the first user pays the cross-encoder's load cost inside
        their own request: traced at **29.7s of a 47.8s first query**, against
        14.5s steady state. It is invisible in evaluation, where one warm-up
        query is amortised over 197, and it is the first thing a human meets.

        Warming by calling ``answer()`` on a greeting does *not* work — the
        router sends it away from retrieval, so the reranker is never touched
        and the penalty simply moves to query one. The models are therefore
        exercised directly.
        """
        import time

        t0 = time.time()
        loaded = []
        try:
            self.retriever.embedder.encode_query("تهيئة")
            loaded.append("embedder")
        except Exception:
            pass
        try:
            if self.retriever.cfg.use_reranker:
                self.retriever.reranker.score("تهيئة", ["نص قانوني للتهيئة"])
                loaded.append("reranker")
        except Exception:
            pass
        try:
            self.llm.generate("مرحبا", max_tokens=1)
            loaded.append("llm")
        except Exception:
            pass
        return {"loaded": loaded, "seconds": round(time.time() - t0, 2)}

    def answer_stream(self, query: str):
        """Yield ``(kind, payload)`` events as the answer is produced.

        Kinds: ``status`` (which node is running), ``sources`` (citations, as
        soon as retrieval resolves), ``token`` (answer text), ``done``
        (:class:`AgentResult`).

        Streaming does not make anything faster — the same 14.5s of work
        happens. What changes is that the user sees the citations at ~5s and
        the first words shortly after, instead of a blank screen until the
        whole answer lands. Prefill of the ~2,000-token context still gates the
        first token, so this is a real but partial improvement, not a fix for
        generation cost.

        The graph is deliberately *not* reused here: LangGraph's ``invoke``
        returns a finished state, so the same nodes are driven directly in order
        to expose the intermediate steps. ``answer()`` stays the graph path and
        remains what the eval calls, so the measured pipeline is never the
        streamed variant.
        """
        import time

        from .nodes import (
            direct_node,
            format_contexts,
            gate_node,
            refuse_node,
            retrieve_node,
            route_node,
        )
        from .prompts import ANSWER_PROMPT, ANSWER_SYSTEM

        # Speculative retrieval — running the router and retrieval concurrently,
        # since retrieval does not depend on the routing decision — was
        # implemented and **measured to gain nothing**: sources appeared at
        # 3.8-5.1s against 4.2s sequential, which is noise. Both stages contend
        # for the same GPU, so threading them serialises them anyway. Removed
        # rather than kept, because concurrency that does not pay is a bug
        # waiting to happen.
        t0 = time.perf_counter()
        state: dict = {"query": query, "trace": []}

        yield ("status", "routing")
        state.update(route_node(state, self.llm))
        if state.get("route") != "retrieve":
            node = direct_node if state.get("route") == "direct" else refuse_node
            state.update(node(state, self.llm) if node is direct_node else node(state))
            yield ("token", state.get("answer", ""))
            yield ("done", self._result(query, state, time.perf_counter() - t0))
            return

        yield ("status", "retrieving")
        state.update(retrieve_node(state, self.retriever))
        # ``sources`` is normally populated by ``generate_node``, i.e. only after
        # the answer is written — which is exactly backwards for a UI that wants
        # to show the evidence while the answer is still streaming. Derive it
        # here from the same hits, with the same top-5 slice the generator sees,
        # so the citations shown are the ones actually used.
        state["sources"] = [h.to_dict() for h in (state.get("hits") or [])[:5]]
        yield ("sources", state["sources"])

        state.update(gate_node(state, self.gate))
        if state.get("refused"):
            state.update(refuse_node(state))
            yield ("token", state.get("answer", ""))
            yield ("done", self._result(query, state, time.perf_counter() - t0))
            return

        yield ("status", "generating")
        hits = (state.get("hits") or [])[:5]
        parts: list[str] = []
        try:
            for tok in self.llm.stream(
                ANSWER_PROMPT.format(
                    contexts=format_contexts(hits), question=query
                ),
                system=ANSWER_SYSTEM,
                max_tokens=800,
            ):
                parts.append(tok)
                yield ("token", tok)
        except Exception as exc:  # keep the contract: a failure still completes
            parts.append(f"تعذّر توليد الإجابة: {exc}")
            yield ("token", parts[-1])

        state["answer"] = "".join(parts).strip()
        yield ("done", self._result(query, state, time.perf_counter() - t0))

    def _result(self, query: str, state: dict, elapsed: float) -> AgentResult:
        gate: GateDecision | None = state.get("gate")
        return AgentResult(
            query=query,
            answer=state.get("answer", ""),
            route=state.get("route", "retrieve"),
            refused=bool(state.get("refused", False)),
            sources=state.get("sources", []),
            gate=gate.to_dict() if gate else None,
            trace=state.get("trace", []),
            latency_s=elapsed,
        )

    def answer(self, query: str) -> AgentResult:
        import time

        t0 = time.time()
        state = self.app.invoke({"query": query, "trace": []})
        gate: GateDecision | None = state.get("gate")
        return AgentResult(
            query=query,
            answer=state.get("answer", ""),
            route=state.get("route", "retrieve"),
            refused=bool(state.get("refused", False)),
            sources=state.get("sources", []),
            gate=gate.to_dict() if gate else None,
            trace=state.get("trace", []),
            latency_s=time.time() - t0,
        )

    @classmethod
    def from_config(
        cls, cfg: C.PipelineConfig, *, model: str | None = None,
        embed_device: str | None = None, rerank_device: str | None = None,
    ) -> "LegalAgent":
        retriever = Retriever.from_config(
            cfg, embed_device=embed_device, rerank_device=rerank_device
        )
        return cls(
            retriever=retriever,
            llm=get_llm(model or cfg.gen_model),
            guardrail=cfg.guardrail,
        )
