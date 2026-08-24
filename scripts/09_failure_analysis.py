"""Failure analysis: where retrieval still loses, and to whom.

    python scripts/09_failure_analysis.py

Aggregate metrics say *how much* is broken; they never say *what*. This script
joins per-question results across every evaluated configuration and answers the
questions that actually drive the next iteration:

- Which questions does the shipped config still miss entirely?
- Are the misses concentrated in a question style (natural vs article lookup) or
  a law?
- Which questions does a *worse* configuration get right? Those are pure losses
  from the current design, and the cheapest wins available.
- How far down the ranking is the answer when it is found but not at rank 1?

Writes reports/failure_analysis.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict

from arabic_legal_rag import config as C
from arabic_legal_rag.arabic import normalize_aggressive
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.evaluation.runner import eval_fingerprint

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

SKIP = {"guardrail_calibration.json", "judge_calibration.json",
        "generation_summary.json"}

#: Article number inside a citation string, e.g. "... — مادة 366".
_ARTICLE_IN_CITATION = re.compile(r"مادة\s*([0-9]+)")


def outranked_by(gold, top: dict) -> str:
    """Classify *what* beat the gold article at rank 1.

    This is the diagnosis the ranking priors were designed from
    (``retrieval/priors.py``), so it lives in a script rather than in a
    README: a design justification that cannot be re-derived from the results
    is an assertion, not a finding.

    The four buckets are mutually exclusive and checked in this order, because
    a chunk that is not a statute article at all cannot meaningfully be "the
    wrong article".
    """
    citation = top.get("citation", "")
    law = normalize_aggressive(citation.split("—")[0])
    gold_law = normalize_aggressive(gold.law_title)
    found = _ARTICLE_IN_CITATION.findall(citation)
    article = found[0] if found else None
    doc_id = top.get("chunk_id", "").split(":")[0]

    if article is None:
        return "a court ruling or preamble, not a statute article"
    if not (law and gold_law and (law in gold_law or gold_law in law)):
        return "a different law, often sharing the article number"
    if article != str(gold.article_no or ""):
        return "the same law, a wrong (usually adjacent) article"
    if doc_id != gold.doc_id:
        return "the same article, a different edition"
    return "the same article, a different chunk of it"


def load_runs(expected_fingerprint: str | None = None) -> dict[str, dict]:
    """Saved runs, excluding any scored against different ground truth.

    The same guard ``10_significance.py`` applies, and for the same reason: the
    "another configuration ranks this first" tables below compare runs to each
    other, so mixing in a run scored on a different labelling silently reports
    a difference in *gold* as a difference in *retrieval*.

    This script did not have the check while the significance script did, which
    is its own lesson — a guard is only as good as the number of places that
    apply it.
    """
    runs = {}
    for path in sorted(C.RESULTS_DIR.glob("*.json")):
        if path.name in SKIP:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or "per_question" not in data:
            continue
        fp = data.get("eval_fingerprint")
        if expected_fingerprint and fp != expected_fingerprint:
            why = (f"fingerprint {fp[:8]}" if fp
                   else "no fingerprint — predates ground-truth tracking")
            print(f"  skipping `{data['name']}` — scored on "
                  f"{data.get('eval_set') or 'an unrecorded eval set'} ({why})")
            continue
        runs[data["name"]] = data
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=C.SHIPPED.name,
                    help="configuration to analyse (default: the shipped one)")
    ap.add_argument("--eval-set", default="eval_set_current.jsonl")
    ap.add_argument("--out", default="failure_analysis.md")
    args = ap.parse_args()

    SHIPPED = args.run
    questions = {q.qid: q for q in read_eval_set(C.EVAL_DIR / args.eval_set)}
    runs = load_runs(eval_fingerprint(list(questions.values())))
    if SHIPPED not in runs:
        raise SystemExit(
            f"no saved run named {SHIPPED!r} scored on {args.eval_set} — "
            f"run scripts/05_run_eval.py first "
            f"(have: {', '.join(sorted(runs)) or 'none'})"
        )

    by_run: dict[str, dict[str, dict]] = {
        name: {r["qid"]: r for r in data["per_question"]} for name, data in runs.items()
    }
    shipped = by_run[SHIPPED]
    retrievable = [
        qid for qid, r in shipped.items() if r["question_type"] == "retrievable"
    ]

    def style(qid: str) -> str:
        note = questions[qid].notes if qid in questions else ""
        return "lookup" if "lookup" in note else "natural"

    def law(qid: str) -> str:
        gold = questions[qid].gold if qid in questions else []
        return gold[0].law_title[:34] if gold else "—"

    misses = [q for q in retrievable if shipped[q]["first_hit_rank"] is None]
    rank1 = [q for q in retrievable if shipped[q]["first_hit_rank"] == 1]
    deep = [
        q for q in retrievable
        if shipped[q]["first_hit_rank"] and shipped[q]["first_hit_rank"] > 1
    ]

    regressions: dict[str, list[str]] = defaultdict(list)
    for qid in misses:
        for name, rows in by_run.items():
            if name != SHIPPED and rows.get(qid, {}).get("first_hit_rank") is not None:
                regressions[qid].append(name)

    lost_rank1: dict[str, list[str]] = defaultdict(list)
    for qid in retrievable:
        if shipped[qid]["first_hit_rank"] == 1:
            continue
        for name, rows in by_run.items():
            if name != SHIPPED and rows.get(qid, {}).get("first_hit_rank") == 1:
                lost_rank1[qid].append(name)

    lines = [
        "# Failure analysis — where retrieval still loses",
        "",
        f"Configuration: `{SHIPPED}`, scored on `{args.eval_set}` "
        f"({len(retrievable)} answerable questions).",
        "",
        "## Outcome distribution",
        "",
        "| outcome | n | share |",
        "|---|---|---|",
        f"| answer at rank 1 | {len(rank1)} | {len(rank1)/len(retrievable)*100:.0f}% |",
        f"| answer at rank 2-10 | {len(deep)} | {len(deep)/len(retrievable)*100:.0f}% |",
        f"| not retrieved at all | {len(misses)} | {len(misses)/len(retrievable)*100:.0f}% |",
        "",
    ]

    style_tot, style_miss = Counter(), Counter()
    law_tot, law_miss = Counter(), Counter()
    for qid in retrievable:
        style_tot[style(qid)] += 1
        law_tot[law(qid)] += 1
        if shipped[qid]["first_hit_rank"] is None:
            style_miss[style(qid)] += 1
            law_miss[law(qid)] += 1

    lines += ["## Miss rate by question style", "",
              "| style | questions | misses | miss rate |", "|---|---|---|---|"]
    for s, n in style_tot.most_common():
        lines.append(f"| {s} | {n} | {style_miss[s]} | {style_miss[s]/n*100:.0f}% |")

    lines += ["", "## Miss rate by law", "",
              "| law | questions | misses | miss rate |", "|---|---|---|---|"]
    for lw, n in law_tot.most_common():
        lines.append(f"| {lw} | {n} | {law_miss[lw]} | {law_miss[lw]/n*100:.0f}% |")

    near_miss = [
        q for q in retrievable
        if shipped[q]["first_hit_rank"] and 2 <= shipped[q]["first_hit_rank"] <= 5
    ]
    buckets = Counter()
    for qid in near_miss:
        q = questions.get(qid)
        retrieved = shipped[qid]["retrieved"]
        if not q or not q.gold or not retrieved:
            continue
        buckets[outranked_by(q.gold[0], retrieved[0])] += 1

    lines += [
        "",
        "## What outranks the answer when it is retrieved but not first",
        "",
        f"{len(near_miss)} questions have gold at ranks 2–5: the answer *is* in the "
        "candidate set, it is simply ordered below something else. That makes them a "
        "ranking problem rather than a retrieval one, and the only way to attack a "
        "ranking problem is to know what is winning. Each row is the rank-1 chunk, "
        "classified against the gold reference.",
        "",
        "| what beat gold at rank 1 | n | share |",
        "|---|---|---|",
    ]
    total_classified = sum(buckets.values()) or 1
    for label, n_b in buckets.most_common():
        lines.append(f"| {label} | {n_b} | {n_b/total_classified*100:.1f}% |")
    lines += [
        "",
        "The first two buckets are what `retrieval/priors.py` targets: "
        "`citation_match` for cross-law collisions, `edition_currency` for "
        "superseded text, `article_kind` for rulings displacing statutes. The "
        "\"wrong adjacent article\" bucket has no countermeasure in the pipeline and "
        "is the largest remaining one.",
    ]

    lines += [
        "",
        "## Recoverable losses — misses that another configuration retrieves",
        "",
        "The cheapest available wins: the answer *is* reachable with machinery"
        " already built, just not by the shipped combination.",
        "",
    ]
    if regressions:
        lines += ["| qid | style | retrieved by | at rank |", "|---|---|---|---|"]
        for qid, names in sorted(regressions.items()):
            rank, best = min((by_run[n][qid]["first_hit_rank"], n) for n in names)
            lines.append(f"| `{qid}` | {style(qid)} | `{best}` | {rank} |")
    else:
        lines.append("_None — nothing this configuration misses is found by another._")

    lines += [
        "",
        "## Rank-1 losses — another configuration ranks it first, this one does not",
        "",
    ]
    if lost_rank1:
        lines += ["| qid | style | shipped rank | ranks 1st under |", "|---|---|---|---|"]
        for qid, names in sorted(lost_rank1.items()):
            rank = shipped[qid]["first_hit_rank"] or "miss"
            lines.append(
                f"| `{qid}` | {style(qid)} | {rank} | "
                f"{', '.join(f'`{n}`' for n in names)} |"
            )
    else:
        lines.append("_None._")

    lines += ["", "## The questions that miss entirely", ""]
    for qid in misses:
        q = questions.get(qid)
        if not q:
            continue
        lines += [
            f"**`{qid}`** ({style(qid)}) — {q.question}",
            "",
            f"- gold: {law(qid)}, article {q.gold[0].article_no or '—'}",
            "- retrieved instead:",
        ]
        for h in shipped[qid]["retrieved"][:3]:
            lines.append(f"    - {h['citation'][:78]} (score {h['score']:.2f})")
        lines.append("")

    out = C.REPORTS_DIR / args.out
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"rank1={len(rank1)}  rank2-10={len(deep)}  miss={len(misses)}")
    print(f"recoverable by another config: {len(regressions)}")
    print(f"rank-1 losses to another config: {len(lost_rank1)}")
    print("by style:", {s: f"{style_miss[s]}/{n} miss" for s, n in style_tot.items()})
    print("by law:", {lw: f"{law_miss[lw]}/{n} miss" for lw, n in law_tot.items()})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
