"""Experiment orchestration: run a config against the eval set, save, compare.

Every run writes a JSON file containing the *full* ``PipelineConfig`` alongside
the numbers. That is what makes a results table trustworthy months later — a
recall figure with no record of the chunk size, retrieval mode, reranker state
and top-k that produced it is an anecdote, not a measurement.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .. import config as C
from ..retrieval.retriever import Retriever
from .dataset import EvalQuestion
from .metrics import (
    GuardrailMetrics,
    QuestionResult,
    RetrievalMetrics,
    aggregate,
    guardrail_metrics,
    score_question,
)

EVAL_KS = (1, 3, 5, 10)


def eval_fingerprint(questions: list[EvalQuestion]) -> str:
    """Stable digest of the *ground truth*, not just the question list.

    Covers each question's gold document ids and probes, so two eval sets that
    ask identical questions but anchor them to different editions of a statute
    produce different fingerprints — which is exactly the case a qid-based check
    misses.
    """
    h = hashlib.blake2b(digest_size=12)
    for q in sorted(questions, key=lambda q: q.qid):
        h.update(q.qid.encode("utf-8"))
        for g in q.gold:
            h.update(g.doc_id.encode("utf-8"))
            h.update(str(g.article_no).encode("utf-8"))
            for p in g.probes:
                h.update(p.encode("utf-8"))
    return h.hexdigest()


@dataclass
class RunResult:
    name: str
    config: dict
    retrieval: RetrievalMetrics
    per_question: list[QuestionResult]
    guardrail: GuardrailMetrics | None = None
    faithfulness: dict | None = None
    timing: dict = field(default_factory=dict)
    environment: dict = field(default_factory=dict)
    #: Ground truth this run was scored against.
    #:
    #: Both fields, not just the name. ``eval_set_full.jsonl`` and
    #: ``eval_set_current.jsonl`` hold the *same qids* and differ only in which
    #: edition each gold points at, so a qid-overlap check — the existing guard
    #: against stale runs — cannot tell them apart. Comparing across them would
    #: silently blend two different ground truths into one "paired" test.
    eval_set: str = ""
    eval_fingerprint: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "eval_set": self.eval_set,
            "eval_fingerprint": self.eval_fingerprint,
            "config": self.config,
            "environment": self.environment,
            "timing": self.timing,
            "retrieval": self.retrieval.to_dict(),
            "guardrail": self.guardrail.to_dict() if self.guardrail else None,
            "faithfulness": self.faithfulness,
            "per_question": [
                {
                    "qid": r.qid,
                    "question_type": r.question_type,
                    "first_hit_rank": r.first_hit_rank,
                    "first_doc_hit_rank": r.first_doc_hit_rank,
                    "first_rule_hit_rank": r.first_rule_hit_rank,
                    "cited_current_edition": r.cited_current_edition,
                    "coverage": round(r.coverage, 4),
                    "top_score": r.top_score,
                    "retrieved": [
                        {
                            "chunk_id": h["chunk_id"],
                            "citation": h["citation"],
                            "score": h["score"],
                        }
                        for h in r.retrieved[:5]
                    ],
                }
                for r in self.per_question
            ],
        }

    def save(self, directory: Path | None = None) -> Path:
        directory = directory or C.RESULTS_DIR
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.json"
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path


def _environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch

        env["torch"] = torch.__version__
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return env


def run_retrieval_eval(
    cfg: C.PipelineConfig,
    questions: list[EvalQuestion],
    *,
    retriever: Retriever | None = None,
    k_max: int = max(EVAL_KS),
    embed_device: str | None = None,
    verbose: bool = True,
    registry=None,  # EditionRegistry | None
    eval_set_name: str = "",
) -> RunResult:
    """Score one pipeline configuration over the eval set.

    ``registry`` defaults to whatever ``scripts/21_detect_editions.py`` last
    wrote. Pass an empty registry to score without edition awareness.

    ``eval_set_name`` is recorded in the result alongside a fingerprint of the
    ground truth, so later comparisons can refuse to pair runs scored against
    different gold.
    """
    retriever = retriever or Retriever.from_config(cfg, embed_device=embed_device)
    if registry is None:
        from ..editions import EditionRegistry

        registry = EditionRegistry.load(C.PROCESSED_DIR / "editions.json")

    results: list[QuestionResult] = []
    t0 = time.time()
    latencies: list[float] = []

    for i, q in enumerate(questions, start=1):
        # Out-of-scope questions are still *retrieved for* — the guardrail can
        # only be measured on the scores retrieval actually returns for them.
        if q.question_type == "no_retrieval":
            results.append(
                QuestionResult(
                    qid=q.qid,
                    question_type=q.question_type,
                    n_gold=0,
                    first_hit_rank=None,
                    first_doc_hit_rank=None,
                    coverage=0.0,
                    top_score=None,
                )
            )
            continue

        t1 = time.time()
        hits = retriever.retrieve(q.question, top_k=k_max)
        latencies.append(time.time() - t1)
        results.append(score_question(q, hits, k_max=k_max, registry=registry))

        if verbose and i % 10 == 0:
            print(f"    {i}/{len(questions)} questions")

    metrics = aggregate(results, ks=EVAL_KS)
    latencies.sort()
    timing = {
        "total_seconds": round(time.time() - t0, 2),
        "median_query_s": round(latencies[len(latencies) // 2], 3) if latencies else None,
        "p90_query_s": (
            round(latencies[int(len(latencies) * 0.9)], 3) if latencies else None
        ),
    }

    return RunResult(
        name=cfg.name,
        config=cfg.to_dict(),
        retrieval=metrics,
        per_question=results,
        timing=timing,
        environment=_environment(),
        eval_set=eval_set_name,
        eval_fingerprint=eval_fingerprint(questions),
    )


def attach_guardrail_metrics(run: RunResult, threshold: float) -> RunResult:
    run.guardrail = guardrail_metrics(run.per_question, threshold)
    return run


# --------------------------------------------------------------------------
# Comparison table
# --------------------------------------------------------------------------


def _delta(new: float, old: float) -> str:
    diff = new - old
    if abs(diff) < 1e-9:
        return "±0.0"
    return f"{'+' if diff > 0 else ''}{diff*100:.1f} pp"


def comparison_markdown(baseline: RunResult, improved: RunResult) -> str:
    """The headline artifact: baseline vs improved, with deltas."""
    b, im = baseline.retrieval, improved.retrieval
    bc, ic = baseline.config, improved.config

    lines = [
        "# Retrieval evaluation — baseline vs improved",
        "",
        f"Eval set: **{b.n_questions}** retrieval-answerable questions, ground truth"
        " anchored to Hugging Face source data (see `evaluation/seed.py`).",
        "",
        "## What changed",
        "",
        "| | baseline | improved |",
        "|---|---|---|",
        f"| chunking | `{bc['chunk']['strategy']}` "
        f"({bc['chunk']['max_tokens']} tok, {bc['chunk']['overlap_tokens']} overlap) "
        f"| `{ic['chunk']['strategy']}` (legal-structure boundaries) |",
        f"| retrieval | `{bc['retrieval']['mode']}` | `{ic['retrieval']['mode']}` "
        "(BM25 + dense, RRF) |",
        f"| reranker | {'yes' if bc['retrieval']['use_reranker'] else 'no'} "
        f"| {'yes' if ic['retrieval']['use_reranker'] else 'no'} |",
        "",
        "## Results",
        "",
        "| metric | baseline | improved | delta |",
        "|---|---|---|---|",
    ]

    for k in EVAL_KS:
        lines.append(
            f"| recall@{k} | {b.recall_at_k[k]:.3f} | {im.recall_at_k[k]:.3f} | "
            f"{_delta(im.recall_at_k[k], b.recall_at_k[k])} |"
        )
    for k in EVAL_KS:
        lines.append(
            f"| MRR@{k} | {b.mrr_at_k[k]:.3f} | {im.mrr_at_k[k]:.3f} | "
            f"{_delta(im.mrr_at_k[k], b.mrr_at_k[k])} |"
        )
    lines.append(
        f"| nDCG@10 | {b.ndcg_at_k[10]:.3f} | {im.ndcg_at_k[10]:.3f} | "
        f"{_delta(im.ndcg_at_k[10], b.ndcg_at_k[10])} |"
    )
    lines.append(
        f"| doc recall@5 | {b.doc_recall_at_k[5]:.3f} | {im.doc_recall_at_k[5]:.3f} | "
        f"{_delta(im.doc_recall_at_k[5], b.doc_recall_at_k[5])} |"
    )
    lines.append(
        f"| article coverage@10 | {b.coverage:.3f} | {im.coverage:.3f} | "
        f"{_delta(im.coverage, b.coverage)} |"
    )

    lines += [
        "",
        "## Budget-matched comparison (the one that counts)",
        "",
        "`recall@k` flatters whichever strategy makes bigger chunks — a 512-token"
        " window is ~2.5x an article chunk, so at k=5 the baseline is handed far more"
        " text. What constrains the real system is the LLM's context window, measured"
        " in tokens. These rows give both configurations the **same token budget** and"
        " ask which one puts the answer inside it.",
        "",
        "| context budget | baseline | improved | delta |",
        "|---|---|---|---|",
    ]
    for budget in sorted(set(b.recall_at_budget) & set(im.recall_at_budget)):
        lines.append(
            f"| recall @ {budget:,} tokens | {b.recall_at_budget[budget]:.3f} | "
            f"{im.recall_at_budget[budget]:.3f} | "
            f"{_delta(im.recall_at_budget[budget], b.recall_at_budget[budget])} |"
        )

    if b.mean_tokens_to_hit and im.mean_tokens_to_hit:
        reduction = (1 - im.mean_tokens_to_hit / b.mean_tokens_to_hit) * 100
        direction = "fewer" if reduction > 0 else "more"
        lines += [
            "",
            f"Mean context tokens needed to reach the answer: baseline"
            f" **{b.mean_tokens_to_hit:,.0f}**, improved"
            f" **{im.mean_tokens_to_hit:,.0f}** —"
            f" **{abs(reduction):.0f}% {direction}** context to reach the same answer.",
        ]

    lines += [
        "",
        f"Median query latency: baseline {baseline.timing.get('median_query_s')}s, "
        f"improved {improved.timing.get('median_query_s')}s.",
        "",
        "`article coverage@10` is the fraction of each gold article's sampled probes"
        " present in the retrieved set. It is the metric that isolates the chunking"
        " change: a strategy can hit recall on a fragment of an article while leaving"
        " most of the provision unretrieved, and the generator then answers from half"
        " a law.",
    ]
    return "\n".join(lines) + "\n"
