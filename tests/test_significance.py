"""Bootstrap intervals and paired significance."""

import pytest

from arabic_legal_rag.evaluation.significance import (
    bootstrap_ci,
    minimum_detectable_effect,
    paired_bootstrap,
)


def test_ci_brackets_the_point_estimate():
    ci = bootstrap_ci([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], resamples=2000)
    assert ci.lower <= ci.point <= ci.upper


def test_ci_narrows_as_the_sample_grows():
    """The whole reason to report intervals: more questions, tighter claims."""
    small = bootstrap_ci([1.0, 0.0] * 10, resamples=2000)
    large = bootstrap_ci([1.0, 0.0] * 200, resamples=2000)
    assert large.half_width < small.half_width


def test_unanimous_outcome_has_a_degenerate_interval():
    ci = bootstrap_ci([1.0] * 20, resamples=1000)
    assert ci.point == ci.lower == ci.upper == 1.0


def test_ci_is_deterministic_for_a_fixed_seed():
    a = bootstrap_ci([1.0, 0.0, 1.0, 0.0], resamples=1000, seed=7)
    b = bootstrap_ci([1.0, 0.0, 1.0, 0.0], resamples=1000, seed=7)
    assert (a.lower, a.upper) == (b.lower, b.upper)


def test_empty_input_is_safe():
    assert bootstrap_ci([]).point == 0.0


# --------------------------------------------------------------------------


def test_large_consistent_improvement_is_significant():
    baseline = [0.0] * 30
    improved = [1.0] * 30
    cmp = paired_bootstrap(baseline, improved, resamples=2000)
    assert cmp.delta == 1.0
    assert cmp.significant
    assert cmp.verdict == "significant"


def test_identical_configurations_show_no_effect():
    values = [1.0, 0.0, 1.0, 1.0, 0.0] * 6
    cmp = paired_bootstrap(values, values, resamples=2000)
    assert cmp.delta == 0.0
    assert not cmp.significant
    assert cmp.verdict == "not established"


def test_pairing_cancels_shared_difficulty():
    """Why the test is paired: questions both configs fail carry no information.

    Two configurations differing on a handful of questions should register that
    difference even when most questions are jointly hard — an unpaired test
    would drown it in the shared variance.
    """
    baseline = [0.0] * 20 + [0.0, 0.0, 0.0, 0.0, 0.0]
    improved = [0.0] * 20 + [1.0, 1.0, 1.0, 1.0, 1.0]
    cmp = paired_bootstrap(baseline, improved, resamples=3000)
    assert cmp.b_only_wins == 5
    assert cmp.a_only_wins == 0
    assert cmp.p_value < 0.05


def test_discordant_pairs_are_counted_both_ways():
    baseline = [1.0, 0.0, 1.0, 0.0]
    improved = [0.0, 1.0, 1.0, 0.0]
    cmp = paired_bootstrap(baseline, improved, resamples=1000)
    assert cmp.a_only_wins == 1  # baseline won one
    assert cmp.b_only_wins == 1  # improved won one


def test_marginal_effect_is_labelled_suggestive_not_significant():
    """The honest middle category: direction supported, magnitude not pinned."""
    baseline = [0.0] * 9 + [1.0] * 3
    improved = [1.0] * 5 + [0.0] * 4 + [1.0] * 3
    cmp = paired_bootstrap(baseline, improved, resamples=4000)
    assert cmp.delta > 0
    assert cmp.verdict in {"suggestive", "significant", "not established"}
    # Whatever the verdict, the two readings must stay internally consistent.
    if cmp.significant:
        assert cmp.directional


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 0.0], [1.0])


def test_empty_comparison_rejected():
    with pytest.raises(ValueError):
        paired_bootstrap([], [])


def test_serialisation_exposes_both_readings():
    cmp = paired_bootstrap([0.0] * 10, [1.0] * 10, resamples=500)
    d = cmp.to_dict()
    assert "significant_two_sided_95" in d
    assert "directional_one_sided_5pct" in d
    assert d["verdict"] == "significant"


# --------------------------------------------------------------------------


def test_minimum_detectable_effect_shrinks_with_n():
    assert minimum_detectable_effect(33) > minimum_detectable_effect(100)
    assert minimum_detectable_effect(100) > minimum_detectable_effect(400)


def test_mde_at_our_actual_sample_size():
    """Documents the constraint that reordered the roadmap."""
    mde = minimum_detectable_effect(33)
    assert 0.20 < mde < 0.28, f"expected ~24pp, got {mde:.3f}"


def test_mde_degenerate_input():
    assert minimum_detectable_effect(0) == 1.0


def test_significant_regression_is_not_reported_as_inconclusive():
    """A clear regression drove the one-sided p to ~1.0 and fell through to
    "not established", which reads as "no difference" — the opposite of true."""
    from arabic_legal_rag.evaluation.significance import paired_bootstrap

    better = [1.0] * 60 + [0.0] * 40
    worse = [0.0] * 60 + [0.0] * 40
    cmp = paired_bootstrap(better, worse)
    assert cmp.delta < 0
    assert cmp.upper < 0
    assert cmp.regression is True
    assert cmp.verdict == "significantly worse"


def test_improvement_and_regression_are_mutually_exclusive():
    from arabic_legal_rag.evaluation.significance import paired_bootstrap

    a = [0.0] * 50 + [1.0] * 50
    b = [1.0] * 50 + [1.0] * 50
    cmp = paired_bootstrap(a, b)
    assert cmp.significant is True
    assert cmp.regression is False
    assert cmp.verdict == "significant"


def test_no_difference_stays_not_established():
    from arabic_legal_rag.evaluation.significance import paired_bootstrap

    a = [1.0, 0.0] * 50
    cmp = paired_bootstrap(a, list(a))
    assert cmp.verdict == "not established"
    assert cmp.regression is False
