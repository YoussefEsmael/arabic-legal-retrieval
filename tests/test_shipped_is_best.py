"""The shipped configuration must be the best one measured.

This guard exists because the failure it catches already happened.
``improved_priors`` was evaluated at 0.782 recall@1 against the shipped 0.736,
reported in the README, and left unshipped. Nothing crashed and no test failed —
``08_chat.py``, the Streamlit app and the agent simply served a pipeline 4.6 pp
worse than the one being advertised. It was found by the user asking whether the
implementation actually used the improvements, not by the test suite.

The rule enforced here: for every saved run scored against the *same ground
truth* as the shipped configuration, either ``SHIPPED`` scores at least as well,
or the variant is listed in ``config.REJECTED_VARIANTS`` with a reason. Silence
is not an option — a better number sitting in ``results/`` now fails the build.
"""

from __future__ import annotations

import json

import pytest

from arabic_legal_rag import config as C

SKIP_FILES = {"guardrail_calibration.json", "judge_calibration.json",
              "generation_summary.json", "latency_sweep.json",
              "morphology_ablation.json", "reranker_comparison.json"}


def _runs() -> dict[str, dict]:
    """Saved runs keyed by name, with their recall@1 and ground-truth fingerprint."""
    out: dict[str, dict] = {}
    for path in sorted(C.RESULTS_DIR.glob("*.json")):
        if path.name in SKIP_FILES or path.name.startswith("reranker_comparison"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or "per_question" not in data:
            continue
        if "name" not in data or "retrieval" not in data:
            continue
        rows = [r for r in data["per_question"] if r["question_type"] == "retrievable"]
        if not rows:
            continue
        hits = sum(1 for r in rows if r.get("first_hit_rank") == 1)
        out[data["name"]] = {
            "recall_at_1": hits / len(rows),
            "fingerprint": data.get("eval_fingerprint"),
            "eval_set": data.get("eval_set"),
            "n": len(rows),
        }
    return out


def test_no_unshipped_variant_beats_the_shipped_one():
    runs = _runs()
    shipped = runs.get(C.SHIPPED.name)
    if shipped is None:
        pytest.skip(f"no saved results for shipped config {C.SHIPPED.name!r}")

    offenders = []
    for name, run in runs.items():
        if name == C.SHIPPED.name or name in C.REJECTED_VARIANTS:
            continue
        # Only compare like with like: a run scored against different gold is
        # not evidence about this one.
        if run["fingerprint"] != shipped["fingerprint"]:
            continue
        if run["recall_at_1"] > shipped["recall_at_1"]:
            offenders.append(
                f"{name} scores {run['recall_at_1']:.3f} against shipped "
                f"{C.SHIPPED.name} at {shipped['recall_at_1']:.3f}"
            )

    assert not offenders, (
        "A measured-better configuration is not being shipped:\n  "
        + "\n  ".join(offenders)
        + "\n\nEither promote it by changing config.SHIPPED, or record why it was "
          "rejected in config.REJECTED_VARIANTS."
    )


def test_rejected_variants_name_real_configs():
    """A typo here would silently exempt nothing, or exempt the wrong thing."""
    for name in C.REJECTED_VARIANTS:
        assert name in C.CONFIGS, f"{name!r} is not a known configuration"


def test_rejected_variants_give_a_reason():
    for name, reason in C.REJECTED_VARIANTS.items():
        assert len(reason) > 25, f"{name} needs a real reason, not {reason!r}"


def test_shipped_is_not_itself_marked_rejected():
    assert C.SHIPPED.name not in C.REJECTED_VARIANTS


def test_shipped_guardrail_threshold_matches_its_models():
    """A stale threshold is a silent correctness failure, not a crash."""
    assert C.SHIPPED.guardrail_is_calibrated(), (
        f"gate threshold was calibrated for "
        f"{C.SHIPPED.guardrail.calibrated_for!r} but the shipped config is "
        f"{C.SHIPPED.guardrail_provenance!r} — re-run scripts/06_calibrate_gate.py"
    )
