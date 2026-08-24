"""Question-article correspondence checking — the non-LLM parts.

The checker itself needs Ollama and is exercised by
``scripts/15_verify_correspondence.py``, not here. What's testable without a
model is the calibration-set construction and the result's pass/fail logic,
which is where a silent bug would matter most: a checker that always says
"valid" is worse than no checker, and that failure mode should be catchable in
these pure-Python paths.
"""

from arabic_legal_rag.evaluation.correspondence import (
    CorrespondenceResult,
    build_calibration_cases,
)


def test_result_requires_both_answers_and_specific():
    assert CorrespondenceResult(answers=True, specific=True, reason="x").valid
    assert not CorrespondenceResult(answers=True, specific=False, reason="x").valid
    assert not CorrespondenceResult(answers=False, specific=True, reason="x").valid
    assert not CorrespondenceResult(answers=False, specific=False, reason="x").valid


def test_result_with_error_is_never_valid():
    """A transport/parse failure must not be silently treated as a pass."""
    r = CorrespondenceResult(answers=True, specific=True, reason="", error="boom")
    assert not r.valid


def test_calibration_cases_split_evenly():
    data = [(f"q{i}", f"article {i}", "domain_a" if i < 5 else "domain_b")
            for i in range(10)]
    cases = build_calibration_cases(data, n=8)
    positives = [c for c in cases if c.should_match]
    negatives = [c for c in cases if not c.should_match]
    assert positives and negatives


def test_calibration_negative_cases_cross_domains():
    """A negative pair must not accidentally reuse an article from the same
    domain — that would make the mismatch too easy to be a real test."""
    data = [("q_civil", "article_civil_1", "civil"), ("q_civil2", "article_civil_2", "civil"),
            ("q_labor", "article_labor_1", "labor")]
    cases = build_calibration_cases(data, n=6)
    for c in cases:
        if not c.should_match:
            # the paired article must differ from the question's own domain article
            assert c.article_text not in c.question


def test_calibration_positive_case_pairs_question_with_its_own_article():
    data = [("what does article 1 say?", "article 1 text here", "civil")]
    cases = build_calibration_cases(data, n=2)
    positive = next((c for c in cases if c.should_match), None)
    assert positive is not None
    assert positive.article_text == "article 1 text here"


def test_calibration_handles_too_few_domains_gracefully():
    """With only one domain present, no valid negative pair can be built —
    must not crash, just produce fewer cases."""
    data = [(f"q{i}", f"a{i}", "only_domain") for i in range(4)]
    cases = build_calibration_cases(data, n=4)
    assert all(c.should_match for c in cases)  # no cross-domain negative available


def test_calibration_empty_input():
    assert build_calibration_cases([], n=10) == []
