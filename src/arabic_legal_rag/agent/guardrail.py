"""The confidence gate — one guardrail, calibrated rather than guessed.

The spec calls for a single mechanism done properly instead of three shallow
ones, so this is the only guardrail in the system and it gets the full
treatment: a defined signal, a calibrated threshold, and a measured error rate
in both directions.

**Which signal.** The pipeline produces three candidate scores and only one of
them can carry an absolute meaning:

- *RRF score* — a function of ranks alone. The top-1 RRF score is nearly
  identical for every query regardless of whether anything relevant was found,
  so thresholding it is meaningless.
- *Cosine similarity* (dense) — has an absolute scale, but a well-known one:
  bge-m3 assigns 0.5-0.6 to loosely topical Arabic text, so the band separating
  "relevant" from "vaguely legal-sounding" is narrow and corpus-dependent.
- *Cross-encoder logit* — a direct judgement about this query/passage pair,
  trained for exactly this decision. This is the signal the gate uses.

**Why calibration, not a magic constant.** A threshold picked by eye optimises
nothing and can be wrong by a wide margin. ``calibrate`` sweeps candidate
thresholds against the eval set — which contains deliberately unanswerable
questions — and picks the one maximising Youden's J (sensitivity + specificity −
1), a balanced criterion that will not collapse to "abstain always" the way
raw accuracy does on an unbalanced set.

**The asymmetry that matters.** Refusing an answerable question is a bad demo;
answering an unanswerable one with a fabricated statute is a bad *legal
assistant*. ``min_precision_on_answerable`` lets the sweep respect that
asymmetry explicitly rather than pretending the two errors cost the same.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .. import config as C


@dataclass
class GateDecision:
    passed: bool
    top_score: float | None
    threshold: float
    n_supporting: int
    reason: str

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "top_score": self.top_score,
            "threshold": self.threshold,
            "n_supporting": self.n_supporting,
            "reason": self.reason,
        }


class ConfidenceGate:
    def __init__(self, cfg: C.GuardrailConfig | None = None) -> None:
        self.cfg = cfg or C.GuardrailConfig()

    def evaluate(self, hits: Sequence) -> GateDecision:
        """Decide whether retrieval is strong enough to answer from."""
        if not hits:
            return GateDecision(
                passed=False,
                top_score=None,
                threshold=self.cfg.min_top_score,
                n_supporting=0,
                reason="لم يُرجع البحث أي نتائج",
            )

        # Max rather than ``hits[0]``: the question the gate asks is "does the
        # retrieved set contain anything relevant", not "is the first item
        # relevant". These coincide when the cross-encoder also does the
        # ordering, but in score-only mode RRF decides position 1 and its logit
        # need not be the highest — reading only position 1 would then refuse
        # perfectly good evidence sitting at position 2.
        scores = [float(h.score) for h in hits]
        top = max(scores)
        supporting = sum(1 for s in scores if s >= self.cfg.min_top_score)

        if top < self.cfg.min_top_score:
            return GateDecision(
                passed=False,
                top_score=top,
                threshold=self.cfg.min_top_score,
                n_supporting=supporting,
                reason=(
                    f"أعلى درجة ثقة {top:.2f} أقل من الحد {self.cfg.min_top_score:.2f}"
                ),
            )

        if supporting < self.cfg.min_supporting_chunks:
            return GateDecision(
                passed=False,
                top_score=top,
                threshold=self.cfg.min_top_score,
                n_supporting=supporting,
                reason=(
                    f"عدد النصوص الداعمة {supporting} أقل من "
                    f"{self.cfg.min_supporting_chunks}"
                ),
            )

        return GateDecision(
            passed=True,
            top_score=top,
            threshold=self.cfg.min_top_score,
            n_supporting=supporting,
            reason=f"ثقة كافية ({top:.2f} ≥ {self.cfg.min_top_score:.2f})",
        )


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


@dataclass
class ThresholdSweepPoint:
    threshold: float
    #: Correctly abstained on unanswerable questions.
    specificity: float
    #: Correctly answered answerable questions.
    sensitivity: float
    youden_j: float

    def to_dict(self) -> dict:
        return {
            "threshold": round(self.threshold, 4),
            "specificity": round(self.specificity, 4),
            "sensitivity": round(self.sensitivity, 4),
            "youden_j": round(self.youden_j, 4),
        }


@dataclass
class CalibrationResult:
    best_threshold: float
    best_point: ThresholdSweepPoint
    sweep: list[ThresholdSweepPoint] = field(default_factory=list)
    n_answerable: int = 0
    n_unanswerable: int = 0

    def to_dict(self) -> dict:
        return {
            "best_threshold": round(self.best_threshold, 4),
            "best_point": self.best_point.to_dict(),
            "n_answerable": self.n_answerable,
            "n_unanswerable": self.n_unanswerable,
            "sweep": [p.to_dict() for p in self.sweep],
        }


def calibrate(
    answerable_scores: Sequence[float],
    unanswerable_scores: Sequence[float],
    *,
    n_steps: int = 80,
    min_precision_on_answerable: float = 0.0,
) -> CalibrationResult:
    """Sweep thresholds and pick the one with the best balanced separation.

    Args:
        answerable_scores: top-1 scores for questions that *do* have an answer
            in the corpus. The gate should pass these.
        unanswerable_scores: top-1 scores for out-of-scope questions. The gate
            should block these.
        min_precision_on_answerable: floor on sensitivity. Set above 0 to forbid
            thresholds that achieve specificity by refusing everything.
    """
    if not answerable_scores or not unanswerable_scores:
        raise ValueError("calibration needs both answerable and unanswerable scores")

    lo = min(min(answerable_scores), min(unanswerable_scores))
    hi = max(max(answerable_scores), max(unanswerable_scores))
    if hi <= lo:
        hi = lo + 1.0
    step = (hi - lo) / max(1, n_steps - 1)

    sweep: list[ThresholdSweepPoint] = []
    for i in range(n_steps):
        t = lo + i * step
        sensitivity = sum(1 for s in answerable_scores if s >= t) / len(answerable_scores)
        specificity = sum(1 for s in unanswerable_scores if s < t) / len(
            unanswerable_scores
        )
        sweep.append(
            ThresholdSweepPoint(
                threshold=t,
                specificity=specificity,
                sensitivity=sensitivity,
                youden_j=sensitivity + specificity - 1.0,
            )
        )

    eligible = [p for p in sweep if p.sensitivity >= min_precision_on_answerable]
    if not eligible:
        eligible = sweep
    best = max(eligible, key=lambda p: (p.youden_j, p.sensitivity))

    return CalibrationResult(
        best_threshold=best.threshold,
        best_point=best,
        sweep=sweep,
        n_answerable=len(answerable_scores),
        n_unanswerable=len(unanswerable_scores),
    )
