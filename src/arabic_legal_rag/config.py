"""Central configuration: paths, model ids, and retrieval defaults.

Everything that an experiment might want to vary lives in a frozen dataclass so
that eval runs can be reproduced from the config object alone (it gets
serialised into every results file).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

# ``parents[2]`` assumes this file lives at ``<checkout>/src/arabic_legal_rag/
# config.py`` — true for an editable install or running straight from a source
# checkout, both dev-time cases. It is **not** true for a normal ``pip install``:
# the package lands in site-packages (e.g.
# ``/usr/local/lib/python3.10/dist-packages/arabic_legal_rag/config.py``), whose
# ancestry has nothing to do with the repo layout. There, ``parents[2]`` resolved
# to ``/usr/local/lib/python3.10`` — no error, just paths pointing at the Python
# stdlib directory instead of the app. The container built, started, passed its
# own import check, and only failed at ``/readyz`` once it tried to open an
# index that was never going to exist there.
#
# ``ALR_PROJECT_ROOT`` lets a real install say where it actually is; the Docker
# image sets it to ``/app``, matching its ``WORKDIR`` and where the compose file
# volume-mounts ``indexes/`` and ``data/processed/``.
PROJECT_ROOT = (
    Path(os.environ["ALR_PROJECT_ROOT"])
    if os.environ.get("ALR_PROJECT_ROOT")
    else Path(__file__).resolve().parents[2]
)

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "eval"
INDEX_DIR = PROJECT_ROOT / "indexes"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"

for _d in (RAW_DIR, PROCESSED_DIR, EVAL_DIR, INDEX_DIR, RESULTS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------

CORPUS_DATASET = "dataflare/egypt-legal-corpus"
INSTRUCT_DATASET = "fr3on/eg-legal-instruction-following"

CORPUS_PARQUET = RAW_DIR / "egypt_legal_corpus.parquet"
INSTRUCT_PARQUET = RAW_DIR / "eg_legal_instructions.parquet"


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

EMBED_MODEL = "BAAI/bge-m3"

#: Arabic-native alternative encoder, evaluated against bge-m3.
#:
#: GATE (General Arabic Text Embedding) is an AraBERT-based sentence-transformer.
#: Its case for this corpus is concrete rather than reputational: AraBERT's
#: Arabic-specific 64k vocabulary tokenises this legal text more compactly than
#: XLM-R (median 159 tokens per chunk against 208), so despite a 512-token limit
#: against bge-m3's 8192 it truncates only 0.7% of chunks.
#:
#: It pools by **mean**, not CLS — see ``embeddings.MODEL_SPECS``.
EMBED_MODEL_GATE = "Omartificial-Intelligence-Space/GATE-AraBert-v1"

#: Cross-encoder, chosen by measurement (``reports/reranker_comparison_*.md``).
#:
#: **Round one** compared three candidates against a no-reranker control on 398
#: lookup questions and the 33 curated ones, all re-scoring an identical cached
#: pool so the model was the only variable:
#:
#:   model                    lookup r@1   curated r@1   ms/query
#:   none (RRF only)              0.319         0.576           0
#:   BAAI/bge-reranker-base       0.379         0.424        1198
#:   ALJIACHI/Mizan-Rerank-v1     0.284         0.455        1824
#:   NAMAA-Space/Namaa-ARA-*      0.555         0.727        4284
#:
#: Namaa won that round, and the conclusion drawn — "the Arabic-native
#: cross-encoder beats the general one" — was **wrong, because the general one
#: tested was the wrong model**. ``bge-reranker-base`` is the weak v1. The
#: obvious comparison, against ``bge-reranker-v2-m3``, was never run.
#:
#: **Round two** ran it, on all 197 answerable questions:
#:
#:   model                    r@1     r@5     MRR@10   ms/query
#:   none (RRF only)          0.492   0.812   0.626           0
#:   Namaa-ARA-Reranker-V1    0.650   0.924   0.765        3867
#:   BAAI/bge-reranker-v2-m3  0.736   0.924   0.814        4205
#:
#: v2-m3 beats Namaa by **+8.6 pp recall@1** at equal cost (+9% latency), and
#: +24.4 pp over no reranker (95% CI [+17.8, +31.5], p<0.001). Note recall@5 is
#: identical for both: the pool is the same, so this is purely an ordering win —
#: which is exactly what recall@1 measures.
#:
#: Namaa is architecturally identical to v2-m3 (XLM-R-large, 24 layers, hidden
#: 1024, vocab 250002), so it is almost certainly an Arabic fine-tune *of* it.
#: The fine-tune cost 8.6 pp. Together with the GATE embedder result
#: (significantly worse than bge-m3 on 5 of 6 metrics), the pattern is that
#: **Arabic-specialised fine-tunes of retrieval models underperformed their
#: multilingual bases on this corpus** — language coverage was not the binding
#: constraint; retrieval-objective training was.
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

#: Previous defaults, kept so both rounds stay reproducible from config alone.
RERANK_MODEL_PREVIOUS = "NAMAA-Space/Namaa-ARA-Reranker-V1"
RERANK_MODEL_V1 = "BAAI/bge-reranker-base"

#: Dev-time generation + judge model. Fits 6GB VRAM at Q4_K_M.
GEN_MODEL = os.getenv("ALR_GEN_MODEL", "qwen2.5:7b-instruct-q4_K_M")
#: Demo-time model for CPU-only deployment (HF Space free tier).
DEMO_GEN_MODEL = os.getenv("ALR_DEMO_MODEL", "qwen2.5:3b-instruct-q4_K_M")
#: LLM-as-judge. Same family as GEN_MODEL — a documented limitation, see README.
JUDGE_MODEL = os.getenv("ALR_JUDGE_MODEL", "qwen2.5:7b-instruct-q4_K_M")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


# --------------------------------------------------------------------------
# Retrieval configuration
# --------------------------------------------------------------------------

ChunkStrategy = Literal["fixed", "article"]
RetrievalMode = Literal["dense", "bm25", "hybrid"]


@dataclass(frozen=True)
class ChunkConfig:
    """How a law document is cut into retrievable units."""

    strategy: ChunkStrategy = "article"
    #: Target size in *tokens* (bge-m3 tokenizer) for the fixed baseline.
    max_tokens: int = 512
    #: Overlap in tokens, fixed strategy only.
    overlap_tokens: int = 64
    #: Article strategy: articles longer than this are split into sub-chunks
    #: that each repeat the article header, so a citation is never lost.
    article_soft_max_tokens: int = 640
    #: Article strategy: consecutive short articles are packed together up to
    #: this budget, to avoid a long tail of 20-token chunks that embed poorly.
    article_pack_min_tokens: int = 120
    #: Embed genre + subject alongside the citation. Deliberately *not* part of
    #: ``slug()``: it changes the embedded text, not the chunks, so the same
    #: ``chunks_*.jsonl`` serves both variants and only ``index_dir`` forks.
    contextual_header: bool = False

    def slug(self) -> str:
        if self.strategy == "fixed":
            return f"fixed_{self.max_tokens}_{self.overlap_tokens}"
        return f"article_{self.article_soft_max_tokens}_{self.article_pack_min_tokens}"


@dataclass(frozen=True)
class RetrievalConfig:
    """How candidates are fetched and ordered."""

    mode: RetrievalMode = "hybrid"
    top_k: int = 5
    #: Candidates pulled from each arm before fusion.
    candidate_k: int = 40
    #: Reciprocal-rank-fusion smoothing constant.
    rrf_k: int = 60
    use_reranker: bool = True
    #: Whether the cross-encoder *reorders* results, or only *scores* them.
    #:
    #: These are two different jobs and the eval showed they should be split.
    #: Letting bge-reranker-base reorder measurably hurt this corpus
    #: (MRR@10 0.645 -> 0.561, recall@1 0.576 -> 0.424): it is weak on Arabic
    #: article-number lookups, which is a large share of real legal queries.
    #: But its logit is the *only* score in the pipeline with an absolute,
    #: thresholdable meaning, and the confidence gate needs one — RRF scores are
    #: rank-derived and near-constant across queries.
    #:
    #: So with ``rerank_for_ordering=False`` the cross-encoder scores only the
    #: final top-k to supply the guardrail's confidence signal, while RRF keeps
    #: the ordering it is better at. Fewer forward passes, better ranking, and
    #: the gate still works.
    rerank_for_ordering: bool = True
    #: How many fused candidates get passed to the (expensive) cross-encoder
    #: when it is reordering. Measured on CPU: 30 candidates of 512 tokens costs
    #: ~20s per query — fine for a batch eval, unusable for a live demo.
    rerank_candidates: int = 30
    #: Drop candidates whose text duplicates a higher-ranked hit. The corpus has
    #: 349 exactly-duplicated documents that otherwise consume top-k slots.
    deduplicate: bool = True
    #: Apply the deterministic score adjustments in ``retrieval/priors.py``
    #: (citation match, statute-over-ruling, edition currency) on top of the
    #: cross-encoder logit before choosing the final order. Only active when
    #: ``rerank_for_ordering`` is also True — in score-only mode RRF already
    #: decides the order and there is nothing for a logit adjustment to affect.
    use_priors: bool = False
    #: Query-side transformation before retrieval: ``none`` | ``hyde`` |
    #: ``multiquery``. See ``retrieval/query_expansion.py``. Costs one LLM call
    #: per query, so results are cached to disk and pre-generated for eval runs.
    query_transform: str = "none"
    #: Paraphrases requested under ``multiquery`` (the original is always kept
    #: in addition).
    n_paraphrases: int = 3

    def slug(self) -> str:
        return f"{self.mode}{'_rerank' if self.use_reranker else ''}_k{self.top_k}"


@dataclass(frozen=True)
class GuardrailConfig:
    """Confidence gate — the single guardrail, done properly.

    ``min_score`` is calibrated against the eval set (see
    ``scripts/05_calibrate_gate.py``), not guessed. Scores are reranker logits
    when the reranker is on, and fused RRF scores otherwise, so the threshold
    is stored per-scorer.
    """

    #: Minimum cross-encoder logit, over the retrieved set, to take the answer
    #: path. Produced by ``scripts/06_calibrate_gate.py``, never guessed.
    #:
    #: Calibrated on 197 answerable and **42** out-of-scope questions under
    #: ``bge-reranker-v2-m3``: **95.4% sensitivity, 100% specificity**.
    #:
    #: The previous value, -3.866, was calibrated against only 8 negatives and
    #: reported 100%/100%. Adding 34 verified adversarial negatives
    #: (``scripts/26_build_adversarial_negatives.py``) showed what that claim was
    #: actually worth: **at -3.866 the specificity is 61.9% — 16 of 42
    #: out-of-scope questions would be answered.** A question about compound
    #: interest retrieves a court ruling *about compound interest*; a request for
    #: legal advice retrieves the statute the advice would concern. Those score
    #: near -0.6, nowhere near the -3.97 ceiling the 8 easy negatives implied.
    #:
    #:   answerable    n=197   min -1.98   median +3.37   max +8.64
    #:   out of scope  n=42    min -8.39   median -4.22   max **-0.61**
    #:
    #: The classes now overlap (answerable min -1.98 sits below out-of-scope max
    #: -0.61), so perfect separation is genuinely unavailable and the sweep buys
    #: specificity with sensitivity. Refusing 4.6% of answerable questions to stop
    #: answering 38% of out-of-scope ones is the right trade for a legal
    #: assistant: a refusal costs a user one retry, a confident answer to an
    #: unanswerable question costs them the assumption that the tool knows when it
    #: does not know.
    #:
    #: This is the **third** correction to this metric, each from making the test
    #: harder rather than the system better — 33 questions said 100%, 197 said
    #: 95%, and 42 real negatives said the specificity half had been 61.9% all
    #: along. The pattern is the point: a guardrail's headline number describes
    #: the difficulty of its test until proven otherwise.
    #:
    #: This value belongs to a specific cross-encoder. Changing ``RERANK_MODEL``
    #: invalidates it — the previous model calibrated to -4.152 on an entirely
    #: different score scale.
    #:
    #: Changing the **embedder** invalidates it too, which is less obvious: the
    #: cross-encoder's scale does not move, but the candidate set it scores does,
    #: so the distribution the threshold was cut against is no longer the same.
    #: ``calibrated_for`` records the provenance and
    #: ``scripts/06_calibrate_gate.py`` refuses to reuse a threshold whose
    #: provenance does not match the running configuration.
    min_top_score: float = float(os.getenv("ALR_GATE_THRESHOLD", "-0.417"))
    #: Minimum number of chunks clearing ``min_top_score`` before answering.
    min_supporting_chunks: int = 1
    #: Which score the threshold belongs to. Guards against silently reusing a
    #: reranker-calibrated threshold on RRF scores, which are not comparable.
    scorer: str = "reranker"
    #: ``embed_model|rerank_model`` the threshold was actually calibrated
    #: against — a **recorded fact, hard-coded**, not derived from the current
    #: model constants.
    #:
    #: It was briefly written as ``f"{EMBED_MODEL}|{RERANK_MODEL}"``, which is
    #: useless: it silently follows whatever model is configured, so the staleness
    #: check it exists to perform always passed. Promoting bge-reranker-v2-m3
    #: reported "calibrated: True" against a threshold cut on Namaa's score
    #: distribution. Update this string only when re-running
    #: ``scripts/06_calibrate_gate.py``, together with ``min_top_score``.
    calibrated_for: str = "BAAI/bge-m3|BAAI/bge-reranker-v2-m3"


@dataclass(frozen=True)
class PipelineConfig:
    """Full, serialisable description of one experiment."""

    name: str = "default"
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    guardrail: GuardrailConfig = field(default_factory=GuardrailConfig)
    embed_model: str = EMBED_MODEL
    rerank_model: str = RERANK_MODEL
    gen_model: str = GEN_MODEL

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def index_dir(self) -> Path:
        """Directory holding this configuration's vectors and BM25 index.

        Keyed by chunking slug, contextual flag *and* embedding model. The model
        belongs in the path because vectors from two encoders are neither
        comparable nor interchangeable — and with 1024-dim bge-m3 against
        768-dim GATE, a silent overwrite would not even fail loudly at load, it
        would fail at search time or, worse, after a partial rebuild.
        """
        suffix = "_ctx" if self.chunk.contextual_header else ""
        if self.embed_model != EMBED_MODEL:
            suffix += "_" + self.embed_model.split("/")[-1].replace(".", "-")
        return INDEX_DIR / (self.chunk.slug() + suffix)

    @property
    def chunks_path(self) -> Path:
        return PROCESSED_DIR / f"chunks_{self.chunk.slug()}.jsonl"

    @property
    def guardrail_provenance(self) -> str:
        """Identity the confidence threshold must have been calibrated against."""
        return f"{self.embed_model}|{self.rerank_model}"

    def guardrail_is_calibrated(self) -> bool:
        return self.guardrail.calibrated_for == self.guardrail_provenance


# --------------------------------------------------------------------------
# The two named configurations the README compares
# --------------------------------------------------------------------------

BASELINE = PipelineConfig(
    name="baseline",
    chunk=ChunkConfig(strategy="fixed", max_tokens=512, overlap_tokens=64),
    retrieval=RetrievalConfig(mode="dense", use_reranker=False),
)

#: The shipped configuration.
#:
#: Note the history, because it is the point of the project: with
#: ``bge-reranker-base`` the cross-encoder was demoted to scoring-only, since
#: letting it reorder cost 15 pp of recall@1. Swapping in an Arabic-native
#: cross-encoder reversed that finding — Namaa reordering beats RRF alone on
#: both eval slices — so ordering is switched back on. The conclusion "reranking
#: hurts" was never about reranking; it was about that particular model on
#: Arabic legal text.
IMPROVED = PipelineConfig(
    name="improved",
    chunk=ChunkConfig(strategy="article"),
    retrieval=RetrievalConfig(
        mode="hybrid", use_reranker=True, rerank_for_ordering=True
    ),
)

#: ``IMPROVED`` plus deterministic contextual enrichment: the embedded text
#: carries genre (statute vs ruling) and subject alongside the citation.
#:
#: Motivated by the recall@1 failure breakdown, not by the literature. Of 69
#: misses, 42% were won by a *different law*, 19% by a *court ruling* beating a
#: statute, and only 4.3% by the wrong article of the right document — so the
#: retriever was losing genre and subject, which the corpus already labels, and
#: not intra-document position, which is what an LLM blurb would supply.
#: See ``chunking/context.py``.
IMPROVED_CONTEXTUAL = PipelineConfig(
    name="improved_contextual",
    chunk=ChunkConfig(strategy="article", contextual_header=True),
    retrieval=RetrievalConfig(
        mode="hybrid", use_reranker=True, rerank_for_ordering=True
    ),
)

#: ``IMPROVED`` with the Arabic-native encoder swapped in. Everything else is
#: held fixed — same chunks, same fusion, same cross-encoder — so a difference
#: here is attributable to the embedder alone.
IMPROVED_GATE = PipelineConfig(
    name="improved_gate",
    chunk=ChunkConfig(strategy="article"),
    retrieval=RetrievalConfig(
        mode="hybrid", use_reranker=True, rerank_for_ordering=True
    ),
    embed_model=EMBED_MODEL_GATE,
)

#: ``IMPROVED`` with the deterministic ranking priors switched on. Everything
#: else held fixed, so the delta is attributable to the priors alone — the
#: point of a dedicated variant rather than a flag flipped ad hoc, which would
#: leave no record of what was actually measured.
IMPROVED_PRIORS = PipelineConfig(
    name="improved_priors",
    chunk=ChunkConfig(strategy="article"),
    retrieval=RetrievalConfig(
        mode="hybrid", use_reranker=True, rerank_for_ordering=True, use_priors=True
    ),
)

#: Query-side transformations, stacked on top of the shipped priors so the delta
#: answers "does this add anything to what already ships" rather than being
#: measured against a weaker configuration it would flatter.
#:
#: Both target the same measured weakness: questions naming neither law nor
#: article score 0.567 against 0.750 for those that name the law. The mismatch is
#: register — colloquial question against statutory prose — so both move the
#: query toward the corpus rather than the reverse.
IMPROVED_HYDE = PipelineConfig(
    name="improved_hyde",
    chunk=ChunkConfig(strategy="article"),
    retrieval=RetrievalConfig(
        mode="hybrid", use_reranker=True, rerank_for_ordering=True,
        use_priors=True, query_transform="hyde",
    ),
)

IMPROVED_MULTIQUERY = PipelineConfig(
    name="improved_multiquery",
    chunk=ChunkConfig(strategy="article"),
    retrieval=RetrievalConfig(
        mode="hybrid", use_reranker=True, rerank_for_ordering=True,
        use_priors=True, query_transform="multiquery",
    ),
)

#: Ordering disabled: the cross-encoder scores only, RRF ranks. This was the
#: shipped configuration while the reranker was ``bge-reranker-base``. Retained
#: as an evaluated variant so the reversal stays reproducible.
IMPROVED_SCORE_ONLY = PipelineConfig(
    name="improved_score_only",
    chunk=ChunkConfig(strategy="article"),
    retrieval=RetrievalConfig(
        mode="hybrid", use_reranker=True, rerank_for_ordering=False
    ),
)

#: Latency-bound configuration for interactive use and the CPU demo.
#:
#: Identical to ``IMPROVED`` except the reranker sees 15 candidates instead of
#: 30. From the sweep (``reports/latency_sweep.md``, n=398): recall@1 is
#: statistically indistinguishable from the full pool (-1.8 pp, 95% CI
#: [-5.0, +1.3]) for a **2.4x speedup**, 5.4s -> 2.2s per query.
#:
#: It is not free, and the eval path deliberately does not use it: recall@5
#: falls 0.796 -> 0.731, and the generator is fed the top 5. So this trades a
#: real slice of answer quality for interactivity — a defensible trade for a
#: demo, not for a measurement. Below 10 candidates the recall@1 loss becomes
#: statistically detectable and the trade stops being worth it.
def _demo_for(shipped: PipelineConfig) -> PipelineConfig:
    """Demo variant of whichever configuration is shipped.

    Derived rather than hard-coded so the demo cannot end up serving a different
    encoder than the one that was evaluated — it would load the shipped index
    with the wrong query encoder and quietly return nonsense.
    """
    return PipelineConfig(
        name="demo",
        chunk=shipped.chunk,
        retrieval=replace(shipped.retrieval, rerank_candidates=15),
        embed_model=shipped.embed_model,
        rerank_model=shipped.rerank_model,
        gen_model=DEMO_GEN_MODEL,
    )


# --------------------------------------------------------------------------
# The shipped configuration — one place, so promoting a variant is one edit
# --------------------------------------------------------------------------

#: Every named configuration, addressable by name from the CLI.
CONFIGS: dict[str, PipelineConfig] = {
    c.name: c
    for c in (
        BASELINE,
        IMPROVED,
        IMPROVED_CONTEXTUAL,
        IMPROVED_GATE,
        IMPROVED_PRIORS,
        IMPROVED_HYDE,
        IMPROVED_MULTIQUERY,
        IMPROVED_SCORE_ONLY,
    )
}


#: Configurations that were evaluated and **deliberately not shipped**, with the
#: reason. This is not documentation — ``tests/test_shipped_is_best.py`` reads it
#: and fails the suite if a saved result beats ``SHIPPED`` and is not listed here.
#:
#: It exists because the failure it prevents already happened: ``improved_priors``
#: was measured at 0.782 against the shipped 0.736, written up in the README, and
#: left unshipped for hours. Nothing broke, no test failed — the demo simply
#: served a worse pipeline than the one being advertised. Centralising the choice
#: in ``SHIPPED`` removed the busywork of promoting a variant but not the
#: possibility of forgetting to.
#:
#: To reject a better-scoring variant, add it here with a reason. To ship it,
#: change ``SHIPPED``. Silence is no longer an option.
REJECTED_VARIANTS: dict[str, str] = {
    "improved_contextual": (
        "genre/subject enrichment: not established on any metric (recall@1 "
        "+1.5 pp, p=0.266) and negative on four; a fixed boilerplate prefix "
        "dilutes short articles most"
    ),
    "improved_gate": (
        "GATE-AraBert-v1 encoder: significantly worse than bge-m3 on five of six "
        "metrics (recall@5 -7.1 pp [-11.7, -3.0])"
    ),
    "improved_hyde": (
        "HyDE: hurt the natural questions it targeted (0.758 -> 0.725) and "
        "significantly worse on four metrics; in legal text the invented "
        "specifics *are* domain vocabulary, so dense retrieval matches the "
        "fabrication"
    ),
    "improved_multiquery": (
        "multi-query fusion: recall@1 significantly worse (-2.0 pp); RRF over "
        "paraphrases dilutes the exact-token signal that article lookups depend on"
    ),
    "improved_score_only": (
        "cross-encoder scoring without reordering: retained as the historical "
        "configuration from the bge-reranker-base era, 0.487 against 0.736"
    ),
    "baseline": "the naive control the project exists to beat",
}


def get_config(name: str) -> PipelineConfig:
    """Resolve a configuration by name, for ``--config`` flags."""
    if name not in CONFIGS:
        raise KeyError(
            f"unknown config {name!r}; known: {', '.join(sorted(CONFIGS))}"
        )
    return CONFIGS[name]


#: What the scripts, the app and the README all mean by "the pipeline".
#:
#: Scripts previously each named ``IMPROVED`` directly, which meant promoting a
#: variant was a seven-file edit with one file inevitably missed — and a missed
#: one does not fail, it silently calibrates or serves the *old* encoder.
#: Override for a whole run with ``ALR_CONFIG=improved_gate``.
#:
#: This pointed at ``improved`` for a while *after* ``improved_priors`` had been
#: measured better (0.782 against 0.736, +4.6 pp, p=0.006). Nothing failed —
#: the chat script, the Streamlit app and the agent simply served a configuration
#: 4.6 pp worse than the one the README reported. Centralising the choice removed
#: the seven-file edit but not the need to actually make it; a measured win is not
#: shipped until this line changes.
#:
#: The gate threshold survives the promotion, checked rather than assumed: under
#: ``improved_priors`` the answerable minimum is -2.65 and the out-of-scope
#: maximum -4.26, so -3.866 still separates them 100%/100% with a slightly wider
#: refusal margin.
SHIPPED: PipelineConfig = CONFIGS[os.getenv("ALR_CONFIG", "improved_priors")]

#: Latency-bound configuration for interactive use and the CPU demo.
#:
#: Identical to the shipped config except the reranker sees 15 candidates
#: instead of 30. From the sweep (``reports/latency_sweep.md``, n=398): recall@1
#: is statistically indistinguishable from the full pool (-1.8 pp, 95% CI
#: [-5.0, +1.3]) for a **2.4x speedup**, 5.4s -> 2.2s per query.
#:
#: It is not free, and the eval path deliberately does not use it: recall@5
#: falls 0.796 -> 0.731, and the generator is fed the top 5. So this trades a
#: real slice of answer quality for interactivity — a defensible trade for a
#: demo, not for a measurement. Below 10 candidates the recall@1 loss becomes
#: statistically detectable and the trade stops being worth it.
DEMO = _demo_for(SHIPPED)
CONFIGS["demo"] = DEMO
