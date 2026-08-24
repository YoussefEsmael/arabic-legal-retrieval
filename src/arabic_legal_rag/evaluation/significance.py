"""Confidence intervals and paired significance tests.

With 33 answerable questions, one question is worth 3 percentage points. Every
recall figure in this repo is quoted to three decimals, which implies a
precision the sample size does not support. This module supplies the error bars
that make those numbers falsifiable.

**Why paired, not independent.** Baseline and improved are evaluated on *the
same questions*. Comparing two independent confidence intervals and checking
whether they overlap is the wrong test and is badly under-powered — it throws
away the pairing, which is exactly where the statistical power lives. If both
configurations fail the same hard question and succeed on the same easy one,
that shared variance should cancel. The paired bootstrap resamples *questions*
and recomputes the difference within each resample, so it does.

**Why bootstrap rather than a t-test.** The per-question outcome is binary (hit
or miss) and the statistic of interest (recall, MRR) is a mean of bounded,
non-normal values on a small sample. Resampling makes no distributional
assumption; a t-test would.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Sequence

DEFAULT_RESAMPLES = 10_000


@dataclass
class Interval:
    point: float
    lower: float
    upper: float
    confidence: float = 0.95

    @property
    def half_width(self) -> float:
        return (self.upper - self.lower) / 2

    def format(self, pct: bool = True) -> str:
        if pct:
            return (
                f"{self.point*100:.1f}% "
                f"[{self.lower*100:.1f}, {self.upper*100:.1f}]"
            )
        return f"{self.point:.3f} [{self.lower:.3f}, {self.upper:.3f}]"

    def to_dict(self) -> dict:
        return {
            "point": round(self.point, 4),
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "confidence": self.confidence,
        }


def bootstrap_ci(
    values: Sequence[float],
    *,
    statistic: Callable[[Sequence[float]], float] | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap CI for a statistic over per-question values."""
    if not values:
        return Interval(0.0, 0.0, 0.0, confidence)

    stat = statistic or (lambda v: sum(v) / len(v))
    rng = random.Random(seed)
    n = len(values)
    point = stat(values)

    draws = []
    for _ in range(resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        draws.append(stat(sample))
    draws.sort()

    alpha = (1.0 - confidence) / 2.0
    lo = draws[int(alpha * resamples)]
    hi = draws[min(resamples - 1, int((1.0 - alpha) * resamples))]
    return Interval(point=point, lower=lo, upper=hi, confidence=confidence)


@dataclass
class PairedComparison:
    """Difference between two configurations on the same questions."""

    delta: float
    lower: float
    upper: float
    #: Share of resamples in which the improvement vanished or reversed. Read as
    #: a one-sided bootstrap p-value for "improved is no better than baseline".
    p_value: float
    n: int
    #: Questions each configuration wins outright — the McNemar discordant pairs.
    a_only_wins: int
    b_only_wins: int

    @property
    def significant(self) -> bool:
        """Two-sided 95%: the strict reading. The interval must clear zero."""
        return self.lower > 0.0

    @property
    def directional(self) -> bool:
        """One-sided at 5%, for the pre-declared hypothesis improved > baseline.

        Reported alongside the interval rather than instead of it. These two can
        legitimately disagree at the margin — a one-sided p of 0.04 with a
        two-sided interval whose lower bound sits on zero is exactly what
        "suggestive but not established" looks like, and collapsing that into a
        single yes/no would hide the ambiguity rather than report it.
        """
        return self.p_value < 0.05

    @property
    def regression(self) -> bool:
        """Two-sided 95%: the interval lies entirely *below* zero."""
        return self.upper < 0.0

    @property
    def verdict(self) -> str:
        """Three outcomes, in both directions.

        A significant regression must not be reported as "not established".
        The one-sided p tests only the pre-declared hypothesis *improved >
        baseline*, so a clear regression drives it to ~1.0 and the old logic
        fell through to "not established" — which reads as "no difference" and
        is the opposite of the truth. This surfaced comparing GATE-AraBert
        against bge-m3, where five of six metrics had intervals entirely below
        zero and every one was labelled inconclusive.
        """
        if self.significant:
            return "significant"
        if self.regression:
            return "significantly worse"
        if self.directional:
            return "suggestive"
        return "not established"

    def format(self) -> str:
        return (
            f"{self.delta*100:+.1f} pp [{self.lower*100:+.1f}, {self.upper*100:+.1f}] "
            f"p={self.p_value:.3f} ({self.verdict})"
        )

    def to_dict(self) -> dict:
        return {
            "delta": round(self.delta, 4),
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "p_value": round(self.p_value, 4),
            "n": self.n,
            "a_only_wins": self.a_only_wins,
            "b_only_wins": self.b_only_wins,
            "significant_two_sided_95": self.significant,
            "regression_two_sided_95": self.regression,
            "directional_one_sided_5pct": self.directional,
            "verdict": self.verdict,
        }


def paired_bootstrap(
    baseline: Sequence[float],
    improved: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedComparison:
    """Paired bootstrap on the per-question difference ``improved - baseline``.

    Both sequences must be aligned: index *i* is the same question in each.
    """
    if len(baseline) != len(improved):
        raise ValueError("paired test needs aligned, equal-length sequences")
    if not baseline:
        raise ValueError("no questions to compare")

    diffs = [b - a for a, b in zip(baseline, improved)]
    n = len(diffs)
    point = sum(diffs) / n

    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        draws.append(sum(sample) / n)
    draws.sort()

    alpha = (1.0 - confidence) / 2.0
    lo = draws[int(alpha * resamples)]
    hi = draws[min(resamples - 1, int((1.0 - alpha) * resamples))]
    p_value = sum(1 for d in draws if d <= 0.0) / resamples

    return PairedComparison(
        delta=point,
        lower=lo,
        upper=hi,
        p_value=p_value,
        n=n,
        a_only_wins=sum(1 for d in diffs if d < 0),
        b_only_wins=sum(1 for d in diffs if d > 0),
    )


def minimum_detectable_effect(n: int, baseline_rate: float = 0.5) -> float:
    """Roughly the smallest difference this sample size can resolve.

    A back-of-envelope 95% figure (1.96 standard errors of a paired proportion
    difference). Useful as a sanity rail: if a reported improvement is below
    this, the eval set is too small to support the claim regardless of what the
    point estimate says.
    """
    if n <= 0:
        return 1.0
    se = (baseline_rate * (1 - baseline_rate) / n) ** 0.5
    return 1.96 * se * (2 ** 0.5)
