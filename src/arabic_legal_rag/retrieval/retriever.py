"""The Retriever facade — one object, every retrieval configuration.

Everything above this layer (eval harness, agent, UI) talks to ``Retriever`` and
never to FAISS, BM25 or the reranker directly. That is what makes the
baseline-vs-improved comparison a config change rather than a code fork, and it
is why the same code path serves the eval numbers and the live demo — a README
claim is only worth something if the deployed system is the thing that was
measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import config as C
from ..arabic import normalize_aggressive
from ..chunking.base import Chunk
from ..indexing.store import ChunkStore
from .fusion import reciprocal_rank_fusion

def _best_rerank_device(fallback: str) -> str:
    """GPU if there is one, else whatever the embedder is using.

    Kept tolerant of a missing or broken torch install: a demo that cannot
    import CUDA should run slowly, not fail to start.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return fallback


def _dedup_key(chunk: Chunk) -> str:
    """Key identifying *exactly* duplicated text, after normalisation.

    This used to be a 300-character prefix, which was wrong on this corpus in a
    way that mattered legally. Egyptian statutes appear as successive **amended
    editions**: the same article, opening with the same words, with new
    provisions appended. A prefix key reads those as duplicates and suppresses
    the amended text in favour of whichever edition happened to rank higher.

    Measured on the article index, 606 chunks across 166 groups share a 300-char
    opening while differing in full text — e.g. `مادة 24` at 683 characters in
    doc_00003 against 635 in doc_00005. Every one of those was a live suppression
    of a distinct provision, and citing a superseded article is a worse failure
    than returning nothing.

    Comparing full normalised text still collapses the genuine redundancy this
    was built for — the 349 exactly-duplicated documents, and the three
    byte-identical copies of قانون الإجراءات الجنائية — because
    ``normalize_aggressive`` already folds whitespace and orthographic variants.
    """
    return normalize_aggressive(chunk.text)


@dataclass
class RetrievedChunk:
    """A retrieval hit, carrying enough provenance to explain itself."""

    chunk: Chunk
    position: int
    score: float
    #: Which score ``score`` came from: "rerank" | "rrf" | "dense" | "bm25".
    score_type: str
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    arm_ranks: dict[str, int] = field(default_factory=dict)
    #: Whether this chunk's document is the edition of its law still in force.
    #:
    #: ``None`` is the common and honest case: most laws in this corpus carry no
    #: amendment marker, so no member of their edition family can be called
    #: superseded. Only where the corpus states which text governs does this
    #: become True/False — and a consumer showing "superseded" must therefore
    #: distinguish False from None, not treat both as "not current".
    is_current_edition: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "citation": self.chunk.citation(),
            "law_name": self.chunk.law_name,
            "doc_id": self.chunk.doc_id,
            "text": self.chunk.text,
            "score": self.score,
            "score_type": self.score_type,
            "dense_score": self.dense_score,
            "bm25_score": self.bm25_score,
            "rerank_score": self.rerank_score,
            "arm_ranks": self.arm_ranks,
            "is_current_edition": self.is_current_edition,
        }


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        cfg: C.RetrievalConfig | None = None,
        *,
        embedder=None,
        reranker=None,
        embed_device: str | None = None,
        rerank_device: str | None = None,
        edition_registry=None,  # EditionRegistry | None
        expansion_llm=None,
        expansion_cache=None,
    ) -> None:
        self.store = store
        self.cfg = cfg or C.RetrievalConfig()
        self._embedder = embedder
        self._reranker = reranker
        self._edition_registry_arg = edition_registry
        self._expansion_llm = expansion_llm
        self._expansion_cache_arg = expansion_cache
        # Query embedding defaults to CPU: a single short query costs ~40ms
        # there, and leaving the GPU free means Ollama keeps the 7B model
        # resident instead of reloading it between turns.
        self._embed_device = embed_device or "cpu"
        # The reranker is the expensive one — ~20s for 30 candidates on CPU
        # versus well under a second on GPU. It gets its own device setting so a
        # batch eval can put it on the GPU while an interactive session, where
        # Ollama owns the GPU, keeps it on CPU with a smaller candidate set.
        # The cross-encoder defaults to the GPU when one exists, rather than
        # inheriting the embedder's CPU default.
        #
        # It used to inherit, on the reasoning that keeping the GPU free let
        # Ollama stay resident. Measured, that reasoning is wrong twice over:
        # generation throughput is unchanged by the cross-encoder's residency
        # (27.9 vs 25.9 tok/s with distinct prompts), while reranking 15
        # candidates costs **25.3s on CPU against 2.0s on GPU** — 12.7x. The
        # inheritance quietly made the demo an order of magnitude slower than
        # every latency number ever measured for it.
        self._rerank_device = rerank_device or _best_rerank_device(self._embed_device)

    # ------------------------------------------------------------------

    @property
    def embed_model(self) -> str:
        """The encoder this store's vectors were built with.

        Read from the index's own metadata rather than from a config object, so
        it cannot drift: whatever produced ``dense.faiss`` is what must encode
        the queries searching it.
        """
        dense = getattr(self.store, "dense", None)
        return getattr(dense, "model_name", None) or C.EMBED_MODEL

    @property
    def embedder(self):
        if self._embedder is None:
            from ..embeddings import get_embedder

            # Must be the encoder the index was *built* with. Defaulting to the
            # global EMBED_MODEL here would encode queries with bge-m3 against
            # GATE-built vectors — a dimension mismatch at best, and where the
            # dimensions happened to agree, silently meaningless similarities.
            self._embedder = get_embedder(
                self._embed_device, model_name=self.embed_model
            )
        return self._embedder

    @property
    def expansion_cache(self):
        """Disk cache of query expansions, loaded once per retriever."""
        if self._expansion_cache_arg is None:
            from .query_expansion import ExpansionCache

            self._expansion_cache_arg = ExpansionCache()
        return self._expansion_cache_arg

    @property
    def expansion_llm(self):
        """LLM for query expansion, loaded only if a transform needs it.

        Returns None when the transform is ``none``, so no configuration without
        expansion ever pays for an Ollama connection. If the LLM is unreachable
        the transform degrades to the untransformed query rather than failing the
        query outright — a cache miss on a live demo should cost recall, not
        raise.
        """
        if getattr(self.cfg, "query_transform", "none") == "none":
            return None
        if self._expansion_llm is None:
            try:
                from ..llm import get_llm

                self._expansion_llm = get_llm()
            except Exception:
                return None
        return self._expansion_llm

    @property
    def _edition_registry(self):
        """Loaded once and cached — reused across every query in a run.

        Not required unless ``cfg.use_priors`` is set, so it costs nothing to
        configurations that don't ask for it: ``EditionRegistry.load`` on a
        missing/empty ``editions.json`` returns an empty registry that answers
        every ``is_current`` check True, which is the same as no registry.
        """
        if self._edition_registry_arg is None:
            from ..editions import EditionRegistry

            self._edition_registry_arg = EditionRegistry.load(
                C.PROCESSED_DIR / "editions.json"
            )
        return self._edition_registry_arg

    @property
    def reranker(self):
        if self._reranker is None:
            from .rerank import get_reranker

            self._reranker = get_reranker(device=self._rerank_device)
        return self._reranker

    # ------------------------------------------------------------------

    def _dense_arm(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.store.dense is None:
            return []
        qv = self.embedder.encode_query(query)
        return self.store.dense.search(qv, k=k)

    def _sparse_arm(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.store.bm25 is None:
            return []
        return self.store.bm25.search(query, k=k)

    def _deduplicate(
        self, ordered: list[tuple[int, float, dict]]
    ) -> list[tuple[int, float, dict]]:
        """Drop candidates whose text duplicates a higher-ranked one.

        The corpus contains 349 exactly-duplicated documents (see
        ``reports/data_profile.md``), and they propagate into the index: a query
        for "قانون رقم 25 لسنة 1920" returned the identical chunk at ranks 1 and
        2, with identical reranker scores. Every duplicate occupies a slot that
        a different provision could have used, so this costs real recall at
        fixed k.

        Deduplicating here rather than at index time is a deliberate trade: the
        principled fix is to drop duplicates before embedding, but the indexes
        are already built and re-embedding costs an hour of GPU time per
        strategy. Applied at retrieval, the policy is identical for every
        configuration, so the baseline-vs-improved comparison stays fair — and
        it also catches near-duplicates that differ only in whitespace, which an
        exact-hash pass at index time would miss.
        """
        seen: set[str] = set()
        out: list[tuple[int, float, dict]] = []
        for pos, score, arm_ranks in ordered:
            key = _dedup_key(self.store.get(pos))
            if key in seen:
                continue
            seen.add(key)
            out.append((pos, score, arm_ranks))
        return out

    def _retrieval_texts(
        self, query: str, cfg: C.RetrievalConfig
    ) -> tuple[list[str], list[str]]:
        """``(dense_texts, sparse_texts)`` for this query under ``cfg``.

        The asymmetry is deliberate. Under ``hyde`` the dense arm searches with a
        generated statute-style passage while **BM25 keeps the original
        question**: a hypothetical invents article and law numbers, and feeding
        an invented "المادة 47" to lexical search retrieves a confidently wrong
        provision. Dense similarity degrades gently on a wrong specific; exact
        term matching does not.

        Under ``multiquery`` both arms see every paraphrase, since paraphrases
        are real reformulations of the question rather than fabricated text.
        """
        kind = getattr(cfg, "query_transform", "none")
        if kind == "none":
            return [query], [query]

        from .query_expansion import expand

        exp = expand(
            query, kind, llm=self.expansion_llm, cache=self.expansion_cache,
            n=getattr(cfg, "n_paraphrases", 3),
        )
        if kind == "hyde":
            return exp.variants, [query]
        return exp.variants, exp.variants

    def _dense_arm_multi(self, texts: list[str], cand_k: int) -> list[tuple[int, float]]:
        """Dense retrieval over one or more query texts, RRF-fused if several."""
        if len(texts) == 1:
            return self._dense_arm(texts[0], cand_k)
        runs = {f"dense_{i}": self._dense_arm(t, cand_k) for i, t in enumerate(texts)}
        fused = reciprocal_rank_fusion(runs, k=self.cfg.rrf_k)
        return [(pos, score) for pos, score, _ in fused[:cand_k]]

    def _sparse_arm_multi(self, texts: list[str], cand_k: int) -> list[tuple[int, float]]:
        if len(texts) == 1:
            return self._sparse_arm(texts[0], cand_k)
        runs = {f"bm25_{i}": self._sparse_arm(t, cand_k) for i, t in enumerate(texts)}
        fused = reciprocal_rank_fusion(runs, k=self.cfg.rrf_k)
        return [(pos, score) for pos, score, _ in fused[:cand_k]]

    def _edition_status(self, chunk) -> bool | None:
        """True/False only where the corpus says which edition governs.

        Returns None for laws with no amendment evidence, which is most of them.
        Collapsing that to False would label perfectly valid text as superseded.
        """
        reg = self._edition_registry
        if reg is None:
            return None
        fam = reg.family_of(chunk.doc_id)
        if fam is None or not fam.ranked:
            return None
        return fam.is_current(chunk.doc_id)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        *,
        override: C.RetrievalConfig | None = None,
    ) -> list[RetrievedChunk]:
        cfg = override or self.cfg
        top_k = top_k or cfg.top_k
        cand_k = max(cfg.candidate_k, top_k)

        # ``query`` stays the user's actual question throughout. Transformations
        # produce *additional retrieval texts*; they never replace the query used
        # for reranking or for the citation prior, both of which must judge
        # against what was really asked.
        dense_texts, sparse_texts = self._retrieval_texts(query, cfg)

        dense_hits = (
            self._dense_arm_multi(dense_texts, cand_k)
            if cfg.mode in ("dense", "hybrid")
            else []
        )
        sparse_hits = (
            self._sparse_arm_multi(sparse_texts, cand_k)
            if cfg.mode in ("bm25", "hybrid")
            else []
        )

        dense_scores = dict(dense_hits)
        sparse_scores = dict(sparse_hits)

        if cfg.mode == "dense":
            ordered = [(p, s, {"dense": i + 1}) for i, (p, s) in enumerate(dense_hits)]
            base_type = "dense"
        elif cfg.mode == "bm25":
            ordered = [(p, s, {"bm25": i + 1}) for i, (p, s) in enumerate(sparse_hits)]
            base_type = "bm25"
        else:
            ordered = reciprocal_rank_fusion(
                {"dense": dense_hits, "bm25": sparse_hits}, k=cfg.rrf_k
            )
            base_type = "rrf"

        if not ordered:
            return []

        if cfg.deduplicate:
            ordered = self._deduplicate(ordered)

        if cfg.use_reranker:
            if cfg.rerank_for_ordering:
                candidates = ordered[: cfg.rerank_candidates]
                order_source = "rerank"
            else:
                # Score-only mode: RRF decides the order, the cross-encoder is
                # consulted purely as a confidence estimator for the guardrail.
                candidates = ordered[:top_k]
                order_source = "rrf"

            ctx = getattr(self.store, "contextual_header", False)
            passages = [
                self.store.get(p).embed_text(contextual=ctx) for p, _, _ in candidates
            ]
            logits = self.reranker.score(query, passages)

            if cfg.use_priors and cfg.rerank_for_ordering:
                from .priors import apply_priors

                cand_chunks = [self.store.get(p) for p, _, _ in candidates]
                adjusted = apply_priors(
                    query, cand_chunks, logits, registry=self._edition_registry
                )
            else:
                adjusted = logits

            indices = (
                np.argsort(-adjusted)[:top_k]
                if cfg.rerank_for_ordering
                else range(len(candidates))
            )

            results = []
            for i in indices:
                pos, fused, arm_ranks = candidates[i]
                results.append(
                    RetrievedChunk(
                        chunk=self.store.get(pos),
                        position=pos,
                        # ``score`` is always the *raw* cross-encoder logit —
                        # never the prior-adjusted one used for ``indices``
                        # above. The guardrail threshold was calibrated against
                        # raw logits; reporting the adjusted value here would
                        # silently invalidate it every time a prior fired.
                        # In score-only mode it may not decrease monotonically down the list,
                        # because the list is ordered by RRF, not by this score.
                        score=float(logits[i]),
                        score_type=order_source,
                        dense_score=dense_scores.get(pos),
                        bm25_score=sparse_scores.get(pos),
                        rerank_score=float(logits[i]),
                        arm_ranks=arm_ranks,
                        is_current_edition=self._edition_status(self.store.get(pos)),
                    )
                )
            return results

        return [
            RetrievedChunk(
                chunk=self.store.get(pos),
                position=pos,
                score=float(score),
                score_type=base_type,
                dense_score=dense_scores.get(pos),
                bm25_score=sparse_scores.get(pos),
                arm_ranks=arm_ranks,
                is_current_edition=self._edition_status(self.store.get(pos)),
            )
            for pos, score, arm_ranks in ordered[:top_k]
        ]

    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        cfg: C.PipelineConfig,
        *,
        embed_device: str | None = None,
        rerank_device: str | None = None,
    ) -> "Retriever":
        store = ChunkStore.load(
            cfg,
            need_dense=cfg.retrieval.mode in ("dense", "hybrid"),
            need_sparse=cfg.retrieval.mode in ("bm25", "hybrid"),
        )
        return cls(
            store,
            cfg.retrieval,
            embed_device=embed_device,
            rerank_device=rerank_device,
        )
