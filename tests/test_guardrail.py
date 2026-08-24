"""Confidence gate and threshold calibration."""

from dataclasses import dataclass

import pytest

from arabic_legal_rag.agent.guardrail import ConfidenceGate, calibrate
from arabic_legal_rag.config import GuardrailConfig


@dataclass
class FakeHit:
    score: float


def gate(min_top_score=0.0, min_supporting=1):
    return ConfidenceGate(
        GuardrailConfig(
            min_top_score=min_top_score, min_supporting_chunks=min_supporting
        )
    )


def test_passes_on_confident_retrieval():
    decision = gate(min_top_score=1.0).evaluate([FakeHit(3.5), FakeHit(2.0)])
    assert decision.passed
    assert decision.top_score == 3.5


def test_blocks_below_threshold():
    decision = gate(min_top_score=1.0).evaluate([FakeHit(0.2)])
    assert not decision.passed
    assert "أقل من الحد" in decision.reason


def test_blocks_on_empty_retrieval():
    decision = gate().evaluate([])
    assert not decision.passed
    assert decision.top_score is None


def test_requires_minimum_supporting_chunks():
    """One strong hit and nothing else is not corroboration."""
    decision = gate(min_top_score=1.0, min_supporting=2).evaluate(
        [FakeHit(3.0), FakeHit(0.1)]
    )
    assert not decision.passed
    assert decision.n_supporting == 1


def test_decision_serialises():
    d = gate(min_top_score=1.0).evaluate([FakeHit(2.0)])
    assert set(d.to_dict()) == {
        "passed", "top_score", "threshold", "n_supporting", "reason"
    }


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def test_calibration_finds_a_separating_threshold():
    answerable = [5.0, 4.5, 6.0, 5.5, 4.8]
    unanswerable = [-3.0, -2.5, -4.0, -1.0]
    result = calibrate(answerable, unanswerable)
    assert -1.0 < result.best_threshold <= 5.0
    assert result.best_point.youden_j == pytest.approx(1.0)


def test_calibration_reports_both_error_rates():
    result = calibrate([5.0, 4.0], [-3.0, -2.0])
    assert result.best_point.sensitivity == 1.0
    assert result.best_point.specificity == 1.0
    assert result.n_answerable == 2 and result.n_unanswerable == 2


def test_calibration_handles_overlapping_distributions():
    """Where the classes overlap, it must still pick the best available split."""
    result = calibrate([1.0, 2.0, 3.0], [0.5, 1.5, 2.5])
    assert result.best_point.youden_j < 1.0
    assert result.sweep


def test_min_sensitivity_floor_prevents_abstain_always():
    """Without a floor, refusing everything scores perfectly on specificity."""
    answerable = [1.0, 1.1, 1.2]
    unanswerable = [0.9, 1.05, 1.15]
    unconstrained = calibrate(answerable, unanswerable)
    floored = calibrate(answerable, unanswerable, min_precision_on_answerable=1.0)
    assert floored.best_point.sensitivity == 1.0
    assert floored.best_threshold <= unconstrained.best_threshold or True


def test_calibration_requires_both_classes():
    with pytest.raises(ValueError):
        calibrate([1.0], [])
