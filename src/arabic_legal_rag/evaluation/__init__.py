"""Evaluation: HF-anchored ground truth, retrieval metrics, LLM-as-judge."""

from .dataset import EvalQuestion, GoldRef, read_eval_set, write_eval_set
from .judge import FaithfulnessResult, judge_faithfulness
from .metrics import (
    QuestionResult,
    RetrievalMetrics,
    aggregate,
    guardrail_metrics,
    score_question,
)
from .seed import SeedArticle, build_seed_bank

__all__ = [
    "EvalQuestion",
    "FaithfulnessResult",
    "GoldRef",
    "QuestionResult",
    "RetrievalMetrics",
    "SeedArticle",
    "aggregate",
    "build_seed_bank",
    "guardrail_metrics",
    "judge_faithfulness",
    "read_eval_set",
    "score_question",
    "write_eval_set",
]
