"""Error bars: bootstrap CIs and paired significance, plus per-class breakdown.

    python scripts/10_significance.py

Runs on saved results — no GPU, no models, seconds to execute. Reads
results/*.json and answers the question the headline table cannot: **is the
improvement larger than the noise of a 33-question sample?**

Also emits the stratified lookup-vs-natural view, because the aggregate was
shown to conceal two opposite effects (see reports/failure_analysis.md).

Writes reports/significance.md.
"""

from __future__ import annotations

import json
import os
import sys

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.evaluation.runner import eval_fingerprint
from arabic_legal_rag.evaluation.significance import (
    bootstrap_ci,
    minimum_detectable_effect,
    paired_bootstrap,
)

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

SKIP = {"guardrail_calibration.json", "judge_calibration.json",
        "generation_summary.json"}
DEFAULT_A, DEFAULT_B = "baseline", "improved"


def load_runs(expected_qids: set[str] | None = None,
              expected_fingerprint: str | None = None,
              ) -> dict[str, dict[str, dict]]:
    """Load per-question results, skipping runs scored on a different eval set.

    Result files accumulate across sessions and configuration renames — a run
    from an earlier, smaller eval set sitting in ``results/`` would otherwise be
    silently mixed into the comparison, or crash it with a ``KeyError`` on a
    question it never saw.
    """
    runs: dict[str, dict[str, dict]] = {}
    for path in sorted(C.RESULTS_DIR.glob("*.json")):
        if path.name in SKIP:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or "per_question" not in data:
            continue
        rows = {r["qid"]: r for r in data["per_question"]}
        # Ground-truth fingerprint check, before the qid check.
        #
        # ``eval_set_full.jsonl`` and ``eval_set_current.jsonl`` contain the
        # *same qids* and differ only in which edition each gold points at, so
        # the qid-overlap guard below passes for both and would happily pair
        # runs scored against different ground truth.
        #
        # A run with *no* fingerprint is also skipped rather than grandfathered:
        # it cannot be verified, and `improved_namaa.json` is exactly such a
        # file — scored on the original labels, same qids, so nothing else would
        # catch it. Re-running an eval is cheap; a silently invalid paired test
        # is not.
        fp = data.get("eval_fingerprint")
        if expected_fingerprint and fp != expected_fingerprint:
            why = (f"fingerprint {fp[:8]}" if fp
                   else "no fingerprint — predates ground-truth tracking")
            print(f"  skipping `{data['name']}` — scored on "
                  f"{data.get('eval_set') or 'an unrecorded eval set'} "
                  f"({why}); re-run 05_run_eval.py to compare it")
            continue
        if expected_qids is not None and not expected_qids.issubset(rows):
            n_have = len(expected_qids & rows.keys())
            print(f"  skipping stale `{data['name']}` "
                  f"({n_have}/{len(expected_qids)} questions, "
                  f"created {str(data.get('created_utc'))[:10]})")
            continue
        runs[data["name"]] = rows
    return runs


def hit_at(row: dict, k: int) -> float:
    rank = row.get("first_hit_rank")
    return 1.0 if rank is not None and rank <= k else 0.0


def rr(row: dict) -> float:
    rank = row.get("first_hit_rank")
    return 1.0 / rank if rank is not None and rank <= 10 else 0.0


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=DEFAULT_A, help="reference run name")
    ap.add_argument("--b", default=DEFAULT_B, help="run compared against --a")
    ap.add_argument("--out", default=None, help="report filename under reports/")
    ap.add_argument("--eval-set", default="eval_set_current.jsonl",
                    help="eval set the runs were scored on")
    args = ap.parse_args()
    BASELINE, SHIPPED = args.a, args.b

    # Must be the same set 05_run_eval scored, or the fingerprint guard in
    # load_runs() rejects every run and the report comes out empty. The default
    # is the *current* labelling — `eval_set_full.jsonl` holds the same qids
    # with the pre-correction gold editions and is only for the paired
    # before/after of that correction, never for headline numbers.
    eval_name = os.getenv("ALR_EVAL_SET", args.eval_set)
    eval_path = C.EVAL_DIR / eval_name
    if not eval_path.exists():
        raise SystemExit(f"no such eval set: {eval_path}")
    questions = {q.qid: q for q in read_eval_set(eval_path)}
    print(f"eval set: {eval_path.name}")

    expected = {q.qid for q in questions.values() if q.question_type == "retrievable"}
    runs = load_runs(expected_qids=expected,
                     expected_fingerprint=eval_fingerprint(list(questions.values())))
    for name in (BASELINE, SHIPPED):
        if name not in runs:
            raise SystemExit(
                f"missing (or stale) results/{name}.json for {eval_path.name} "
                "— run scripts/05_run_eval.py"
            )

    qids = sorted(
        qid for qid, r in runs[SHIPPED].items() if r["question_type"] == "retrievable"
    )
    n = len(qids)

    def style(qid: str) -> str:
        return "lookup" if "lookup" in questions[qid].notes else "natural"

    lookup = [q for q in qids if style(q) == "lookup"]
    natural = [q for q in qids if style(q) == "natural"]

    mde = minimum_detectable_effect(n)
    lines = [
        "# Error bars — is the improvement real?",
        "",
        f"Eval set: **{n} answerable questions**. 10,000 bootstrap resamples, "
        "95% percentile intervals.",
        "",
        f"**Minimum detectable effect at this sample size: ~{mde*100:.0f} pp.** Any "
        "reported difference smaller than that is indistinguishable from resampling "
        "noise, whatever the point estimate says.",
        "",
        "## Metrics with confidence intervals",
        "",
        f"| metric | `{BASELINE}` | `{SHIPPED}` |",
        "|---|---|---|",
    ]

    metrics = [
        ("recall@1", lambda r: hit_at(r, 1)),
        ("recall@3", lambda r: hit_at(r, 3)),
        ("recall@5", lambda r: hit_at(r, 5)),
        ("recall@10", lambda r: hit_at(r, 10)),
        ("MRR@10", rr),
        ("coverage", lambda r: r.get("coverage", 0.0)),
    ]

    for label, fn in metrics:
        b = bootstrap_ci([fn(runs[BASELINE][q]) for q in qids])
        i = bootstrap_ci([fn(runs[SHIPPED][q]) for q in qids])
        lines.append(f"| {label} | {b.format()} | {i.format()} |")

    lines += [
        "",
        f"## Paired comparison — `{SHIPPED}` vs `{BASELINE}`",
        "",
        "Paired on the same questions: shared difficulty cancels, which is where the "
        "statistical power comes from. Comparing two independent intervals for overlap "
        "would be the wrong test and much weaker.",
        "",
        f"| metric | delta | 95% CI | p | `{SHIPPED}` wins / `{BASELINE}` wins "
        "| verdict |",
        "|---|---|---|---|---|---|",
    ]

    verdicts = {}
    for label, fn in metrics:
        cmp = paired_bootstrap(
            [fn(runs[BASELINE][q]) for q in qids],
            [fn(runs[SHIPPED][q]) for q in qids],
        )
        verdicts[label] = cmp
        mark = "**" if cmp.verdict == "significant" else ""
        lines.append(
            f"| {label} | {cmp.delta*100:+.1f} pp | "
            f"[{cmp.lower*100:+.1f}, {cmp.upper*100:+.1f}] | {cmp.p_value:.3f} | "
            f"{cmp.b_only_wins} / {cmp.a_only_wins} | {mark}{cmp.verdict}{mark} |"
        )

    lines += [
        "",
        "## Stratified: article lookups vs natural questions",
        "",
        f"{len(lookup)} lookup and {len(natural)} natural questions. Reported "
        "separately because the aggregate was shown to average two opposite effects "
        "(see `failure_analysis.md`). Intervals on these subsets are wide — treat "
        "them as direction, not measurement.",
        "",
        "| configuration | lookup recall@1 | natural recall@1 |",
        "|---|---|---|",
    ]
    for name in sorted(runs):
        lk = bootstrap_ci([hit_at(runs[name][q], 1) for q in lookup]) if lookup else None
        nt = bootstrap_ci([hit_at(runs[name][q], 1) for q in natural]) if natural else None
        mark = "**" if name == SHIPPED else ""
        lines.append(
            f"| {mark}`{name}`{mark} | {lk.format() if lk else '—'} | "
            f"{nt.format() if nt else '—'} |"
        )

    lines += [
        "",
        "## What this means",
        "",
    ]
    sig = [m for m, c in verdicts.items() if c.verdict == "significant"]
    sugg = [m for m, c in verdicts.items() if c.verdict == "suggestive"]
    null = [m for m, c in verdicts.items() if c.verdict == "not established"]
    worse = [m for m, c in verdicts.items() if c.verdict == "significantly worse"]

    if sig:
        lines.append(
            f"- **Significant** (two-sided 95% interval clears zero): {', '.join(sig)}. "
            f"`{SHIPPED}` is better than `{BASELINE}` on these by more than resampling "
            "noise explains."
        )
    if worse:
        lines.append(
            f"- **Significantly worse**: {', '.join(worse)}. `{SHIPPED}` *loses* to "
            f"`{BASELINE}` on these, and the interval clears zero in the negative "
            "direction. This is a distinct verdict from \"not established\" on "
            "purpose — a regression that reads as \"no difference\" is how a bad "
            "change ships."
        )
    if sugg:
        lines.append(
            f"- **Suggestive** ({', '.join(sugg)}): the one-sided bootstrap p is below "
            "0.05 and the point estimates are large, but the two-sided 95% interval "
            "touches zero. The direction is supported; the magnitude is not pinned "
            "down. Honest phrasing is \"improves retrieval, effect size uncertain\"."
        )
    if null:
        lines.append(
            f"- **Not established**: {', '.join(null)}. The observed difference is "
            f"within what resampling {n} questions can produce by chance. That is not "
            "evidence of equivalence — it is absence of evidence either way."
        )

    if not sig and not sugg:
        headline = (
            f"- **No metric supports shipping `{SHIPPED}` over `{BASELINE}`.** "
            "Every difference is either a regression or inside the noise floor."
        )
    elif worse:
        headline = (
            f"- **Mixed result.** `{SHIPPED}` wins on {len(sig)} metric(s) and loses "
            f"significantly on {len(worse)}. A change that trades one metric for "
            "another is a decision, not an improvement, and the trade has to be "
            "argued rather than averaged away."
        )
    else:
        headline = (
            f"- **`{SHIPPED}` is the better configuration on this eval set**, "
            f"significant on {len(sig)} of {len(verdicts)} metrics with no "
            "significant regression."
        )

    lines += [
        "",
        f"- **The eval set, not the retriever, is what limits the next step.** At "
        f"n={n} this suite resolves differences of roughly {mde*100:.0f} pp. Anything "
        "smaller than that cannot be measured here, so a change projected below the "
        "threshold should not be evaluated against this set at all — expand the set "
        "first.",
        "",
        headline,
    ]

    out = C.REPORTS_DIR / (args.out or "significance.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"n={n}  minimum detectable effect ≈ {mde*100:.1f} pp\n")
    for label, cmp in verdicts.items():
        print(f"  {label:<10} {cmp.format()}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
