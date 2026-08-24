"""Retrieval metrics, scored against HF-anchored ground truth.

Four numbers, each answering a different question:

``recall@k``      Did any top-k chunk contain gold article text? The headline
                  number — if this is low nothing downstream can be right.
``mrr@k``         How high up? A system that puts the answer at rank 5 forces
                  the generator to read four irrelevant articles first, which
                  on a 7B model is where hallucination starts.
``doc_recall@k``  Did we at least reach the right *law*? Degrades more
                  gracefully than ``recall@k`` and separates "retrieved the
                  wrong statute entirely" from "right statute, wrong article".
``coverage@k``    Fraction of the gold article's probes covered by the union of
                  the top-k. This is the chunking-sensitive metric: a strategy
                  that slices articles apart can hit ``recall@k`` on a fragment
                  while leaving most of the provision unretrieved, and the
                  generator then answers from half a law.

``recall@budget`` Recall when both systems are given the **same number of
                  context tokens** rather than the same number of chunks.

That last one exists because ``recall@k`` is not a fair comparison between
chunking strategies, and quoting it alone would be a rigged experiment. A
512-token fixed window is roughly 2.5x the size of a 200-token article chunk, so
at k=5 the baseline is handed ~2,560 tokens of context while the article
strategy gets ~1,000. A larger net catches more fish; that says nothing about
whether it is aimed better.

What actually matters downstream is the LLM's context window, which is measured
in tokens, not chunks. ``recall_at_budget`` fills each system's top-k up to an
identical token budget and asks which one put the answer inside it. If the
article strategy wins on *that*, the win is real.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ..arabic import normalize_aggressive
from .dataset import EvalQuestion, GoldRef


def chunk_hits_gold(chunk_text: str, gold: GoldRef) -> set[str]:
    """Which of ``gold``'s probes appear in this chunk."""
    norm = normalize_aggressive(chunk_text)
    return {p for p in gold.probes if p and p in norm}


def _article_numbers(chunk) -> set[str]:
    """Article numbers a chunk covers — it may pack a range, "مادة 2–مادة 4"."""
    label = getattr(chunk, "article_label", None) or ""
    return set(re.findall(r"\d+", label))


def chunk_is_same_provision(chunk, gold: GoldRef, registry) -> bool:
    """Whether ``chunk`` holds the gold provision, in *any* edition of the law.

    Probe matching is textual, so it cannot see across editions: the same article
    transcribed twice differs by `فى`/`في`, by `(316) :` against `316 –`, by a
    `0` standing in for a full stop. Every one of those defeats a substring probe
    while leaving the rule identical.

    This match is structural instead — same edition family, same article number —
    which answers "did retrieval find the right rule?" without conceding
    "did it cite the text in force?". Those two questions fail independently and
    are reported as separate metrics; this one must never be substituted for
    ``recall@k``, or a superseded article would start counting as a clean hit.
    """
    if registry is None:
        return False
    if not registry.same_family(chunk.doc_id, gold.doc_id):
        return False
    return gold.article_no is not None and str(gold.article_no) in _article_numbers(chunk)


#: Context-token budgets at which the budget-matched comparison is reported.
#: 2560 = the tokens a 5-chunk top-k costs the fixed baseline, i.e. the budget
#: the naive configuration implicitly consumes.
BUDGETS: tuple[int, ...] = (1024, 2560, 5120)


@dataclass
class QuestionResult:
    qid: str
    question_type: str
    n_gold: int
    #: 1-based rank of the first chunk hitting any gold probe, else None.
    first_hit_rank: int | None
    #: 1-based rank of the first chunk from a gold document, else None.
    first_doc_hit_rank: int | None
    #: Fraction of all gold probes covered by the union of retrieved chunks.
    coverage: float
    top_score: float | None
    #: Cumulative context tokens consumed to reach ``first_hit_rank``. None on a
    #: miss. This is what makes the budget-matched comparison computable.
    tokens_to_first_hit: int | None = None
    #: Total tokens across all retrieved chunks.
    tokens_retrieved: int = 0
    retrieved: list[dict] = field(default_factory=list)
    #: 1-based rank of the first chunk holding the gold provision in *any*
    #: edition — textual hit or same-family same-article. Never below
    #: ``first_hit_rank``; the gap is what edition differences cost.
    first_rule_hit_rank: int | None = None
    #: Whether the chunk at ``first_rule_hit_rank`` is the edition in force.
    #: None when the rule was not found, or when its family carries no version
    #: evidence and no member can be called superseded.
    cited_current_edition: bool | None = None

    def recall_at_budget(self, budget: int) -> float:
        """Did the answer land inside ``budget`` context tokens?"""
        if self.tokens_to_first_hit is None:
            return 0.0
        return 1.0 if self.tokens_to_first_hit <= budget else 0.0

    def recall_at(self, k: int) -> float:
        return 1.0 if self.first_hit_rank is not None and self.first_hit_rank <= k else 0.0

    def rule_recall_at(self, k: int) -> float:
        """Recall tolerant of which edition the article came from."""
        return (
            1.0
            if self.first_rule_hit_rank is not None and self.first_rule_hit_rank <= k
            else 0.0
        )

    def doc_recall_at(self, k: int) -> float:
        return (
            1.0
            if self.first_doc_hit_rank is not None and self.first_doc_hit_rank <= k
            else 0.0
        )

    def rr_at(self, k: int) -> float:
        if self.first_hit_rank is None or self.first_hit_rank > k:
            return 0.0
        return 1.0 / self.first_hit_rank

    def ndcg_at(self, k: int) -> float:
        """Binary-relevance nDCG. With one relevant item, IDCG = 1."""
        if self.first_hit_rank is None or self.first_hit_rank > k:
            return 0.0
        return 1.0 / math.log2(self.first_hit_rank + 1)


def score_question(
    question: EvalQuestion,
    retrieved: list,  # list[RetrievedChunk]
    k_max: int | None = None,
    registry=None,  # EditionRegistry | None
) -> QuestionResult:
    """Score one question's retrieval against its HF-derived gold refs.

    ``registry`` enables the edition-aware pair (``first_rule_hit_rank``,
    ``cited_current_edition``). Omitting it leaves those None and every existing
    metric byte-identical, so results predating edition support stay comparable.
    """
    hits = retrieved if k_max is None else retrieved[:k_max]
    gold_doc_ids = {g.doc_id for g in question.gold}
    all_probes = {p for g in question.gold for p in g.probes}

    first_hit: int | None = None
    first_doc_hit: int | None = None
    first_rule_hit: int | None = None
    cited_current: bool | None = None
    covered: set[str] = set()
    cumulative_tokens = 0
    tokens_to_first_hit: int | None = None

    for rank, hit in enumerate(hits, start=1):
        text = hit.chunk.text
        cumulative_tokens += int(getattr(hit.chunk, "n_tokens", 0) or 0)
        matched: set[str] = set()
        for gold in question.gold:
            matched |= chunk_hits_gold(text, gold)
        if matched:
            covered |= matched
            if first_hit is None:
                first_hit = rank
                # Budget consumed *including* this chunk — the context the LLM
                # would have to be given for the answer to be present.
                tokens_to_first_hit = cumulative_tokens
        if first_rule_hit is None and (
            matched
            or any(
                chunk_is_same_provision(hit.chunk, gold, registry)
                for gold in question.gold
            )
        ):
            first_rule_hit = rank
            if registry is not None:
                fam = registry.family_of(hit.chunk.doc_id)
                # Only meaningful where the corpus says which text is in force.
                if fam is not None and fam.ranked:
                    cited_current = fam.is_current(hit.chunk.doc_id)
        if first_doc_hit is None and hit.chunk.doc_id in gold_doc_ids:
            first_doc_hit = rank

    coverage = len(covered) / len(all_probes) if all_probes else 0.0

    return QuestionResult(
        qid=question.qid,
        question_type=question.question_type,
        n_gold=len(question.gold),
        first_hit_rank=first_hit,
        first_doc_hit_rank=first_doc_hit,
        coverage=coverage,
        top_score=float(hits[0].score) if hits else None,
        tokens_to_first_hit=tokens_to_first_hit,
        tokens_retrieved=cumulative_tokens,
        retrieved=[h.to_dict() for h in hits],
        first_rule_hit_rank=first_rule_hit,
        cited_current_edition=cited_current,
    )


@dataclass
class RetrievalMetrics:
    n_questions: int
    recall_at_k: dict[int, float]
    doc_recall_at_k: dict[int, float]
    mrr_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    coverage: float
    recall_at_budget: dict[int, float] = field(default_factory=dict)
    #: Mean context tokens consumed to reach the answer (hits only).
    mean_tokens_to_hit: float | None = None

    def to_dict(self) -> dict:
        return {
            "n_questions": self.n_questions,
            "recall_at_k": {str(k): round(v, 4) for k, v in self.recall_at_k.items()},
            "doc_recall_at_k": {
                str(k): round(v, 4) for k, v in self.doc_recall_at_k.items()
            },
            "mrr_at_k": {str(k): round(v, 4) for k, v in self.mrr_at_k.items()},
            "ndcg_at_k": {str(k): round(v, 4) for k, v in self.ndcg_at_k.items()},
            "coverage": round(self.coverage, 4),
            "recall_at_budget": {
                str(b): round(v, 4) for b, v in self.recall_at_budget.items()
            },
            "mean_tokens_to_hit": (
                round(self.mean_tokens_to_hit, 1)
                if self.mean_tokens_to_hit is not None
                else None
            ),
        }


def aggregate(
    results: list[QuestionResult], ks: tuple[int, ...] = (1, 3, 5, 10)
) -> RetrievalMetrics:
    """Aggregate over retrievable questions only.

    Out-of-scope and no-retrieval questions have no gold passage by
    construction; averaging them in would drag recall down for a system that is
    behaving correctly. They are scored separately by the guardrail metrics.
    """
    scored = [r for r in results if r.question_type == "retrievable"]
    n = len(scored)
    if n == 0:
        return RetrievalMetrics(0, {}, {}, {}, {}, 0.0)

    hit_tokens = [
        r.tokens_to_first_hit for r in scored if r.tokens_to_first_hit is not None
    ]

    return RetrievalMetrics(
        n_questions=n,
        recall_at_k={k: sum(r.recall_at(k) for r in scored) / n for k in ks},
        doc_recall_at_k={k: sum(r.doc_recall_at(k) for r in scored) / n for k in ks},
        mrr_at_k={k: sum(r.rr_at(k) for r in scored) / n for k in ks},
        ndcg_at_k={k: sum(r.ndcg_at(k) for r in scored) / n for k in ks},
        coverage=sum(r.coverage for r in scored) / n,
        recall_at_budget={
            b: sum(r.recall_at_budget(b) for r in scored) / n for b in BUDGETS
        },
        mean_tokens_to_hit=(sum(hit_tokens) / len(hit_tokens) if hit_tokens else None),
    )


# --------------------------------------------------------------------------
# Guardrail metrics
# --------------------------------------------------------------------------


@dataclass
class GuardrailMetrics:
    """How well the confidence gate separates answerable from unanswerable.

    ``abstain_recall`` — of questions with no answer in the corpus, how many did
    the gate correctly refuse. ``false_abstain`` — of answerable questions, how
    many it wrongly refused. The second is the one that makes a demo useless, so
    both are reported; a gate tuned only on the first is a gate that says "I
    don't know" to everything.
    """

    n_answerable: int
    n_unanswerable: int
    abstain_recall: float
    false_abstain_rate: float

    def to_dict(self) -> dict:
        return {
            "n_answerable": self.n_answerable,
            "n_unanswerable": self.n_unanswerable,
            "abstain_recall": round(self.abstain_recall, 4),
            "false_abstain_rate": round(self.false_abstain_rate, 4),
        }


def guardrail_metrics(
    results: list[QuestionResult], threshold: float
) -> GuardrailMetrics:
    answerable = [r for r in results if r.question_type == "retrievable"]
    unanswerable = [r for r in results if r.question_type == "out_of_scope"]

    def abstains(r: QuestionResult) -> bool:
        return r.top_score is None or r.top_score < threshold

    return GuardrailMetrics(
        n_answerable=len(answerable),
        n_unanswerable=len(unanswerable),
        abstain_recall=(
            sum(abstains(r) for r in unanswerable) / len(unanswerable)
            if unanswerable
            else 0.0
        ),
        false_abstain_rate=(
            sum(abstains(r) for r in answerable) / len(answerable) if answerable else 0.0
        ),
    )
