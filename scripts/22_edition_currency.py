"""Is the pipeline citing law that is still in force?

    python scripts/22_edition_currency.py --run improved

Reads saved results — no GPU, no models. Answers two questions the retrieval
metrics cannot:

  * **rule recall** — was the right *provision* retrieved, in any edition?
  * **edition currency** — was the edition retrieved the one still in force?

Both matter and they fail independently. A system can find the correct article
and cite a repealed version of it, which in legal QA is worse than returning
nothing: the answer looks sourced and is wrong.

Writes reports/edition_currency.md.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys

from arabic_legal_rag import config as C
from arabic_legal_rag.editions import EditionRegistry
from arabic_legal_rag.evaluation.dataset import read_eval_set

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

#: Suffixed per run — a single filename silently overwrote the shipped
#: config's report with whatever variant was scored last.
def out_path(run: str) -> "object":
    stem = ("edition_currency" if run == C.SHIPPED.name
            else f"edition_currency_{run}")
    return C.REPORTS_DIR / f"{stem}.md"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=C.SHIPPED.name, help="results/<name>.json")
    ap.add_argument("--eval-set", default="eval_set_current.jsonl")
    args = ap.parse_args()

    reg = EditionRegistry.load(C.PROCESSED_DIR / "editions.json")
    if not reg.families:
        raise SystemExit("no editions.json — run scripts/21_detect_editions.py")

    questions = {q.qid: q for q in read_eval_set(C.EVAL_DIR / args.eval_set)}
    path = C.RESULTS_DIR / f"{args.run}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in data["per_question"] if r["question_type"] == "retrievable"]
    if "first_rule_hit_rank" not in rows[0]:
        raise SystemExit(f"{path.name} predates edition metrics — re-run 05_run_eval.py")

    n = len(rows)
    strict = {k: sum(1 for r in rows if r["first_hit_rank"] and r["first_hit_rank"] <= k) / n
              for k in (1, 5, 10)}
    rule = {k: sum(1 for r in rows
                   if r["first_rule_hit_rank"] and r["first_rule_hit_rank"] <= k) / n
            for k in (1, 5, 10)}

    judged = [r for r in rows if r["cited_current_edition"] is not None]
    cited_current = sum(1 for r in judged if r["cited_current_edition"])

    # Where does the eval's own gold point?
    quadrant: collections.Counter = collections.Counter()
    for r in judged:
        gold_doc = questions[r["qid"]].gold[0].doc_id
        quadrant[(reg.is_current(gold_doc), bool(r["cited_current_edition"]))] += 1

    gold_superseded = sum(v for (g, _), v in quadrant.items() if not g)

    lines = [
        "# Edition currency — is the cited law still in force?",
        "",
        f"Run: `{args.run}`, {n} answerable questions, "
        f"{len(reg.families)} edition families.",
        "",
        "## Two metrics, because they fail independently",
        "",
        "| k | strict recall@k | rule recall@k | gap |",
        "|---|---|---|---|",
    ]
    for k in (1, 5, 10):
        lines.append(f"| {k} | {strict[k]:.3f} | {rule[k]:.3f} | "
                     f"+{(rule[k]-strict[k])*100:.1f} pp |")

    lines += [
        "",
        "*Strict recall* requires the retrieved text to contain the gold "
        "article's probes. *Rule recall* also credits the same article of the "
        "same statute in a different edition — the right provision, a different "
        "printing. The gap is what edition differences alone cost the headline "
        "number.",
        "",
        "## Currency, where the corpus says which edition governs",
        "",
        f"Only families carrying an explicit amendment marker can be judged; "
        f"**{len(judged)}** questions qualify.",
        "",
        f"- Cited the edition in force: **{cited_current}/{len(judged)}**",
        f"- Cited a **superseded** edition: **{len(judged)-cited_current}/{len(judged)}**",
        "",
        "## The eval set is part of the problem",
        "",
        "| gold points at | retrieved | n |",
        "|---|---|---|",
    ]
    for (g, c), v in sorted(quadrant.items(), reverse=True):
        lines.append(f"| {'current' if g else '**superseded**'} | "
                     f"{'current' if c else '**superseded**'} | {v} |")

    lines += [
        "",
        f"**{gold_superseded} of {len(judged)}** of these questions have gold "
        "pointing at the superseded edition. The eval therefore *rewards* citing "
        "repealed text, and penalises retrieval that returns the amended text "
        "instead — the opposite of what a legal assistant should optimise for. "
        "This is a labelling defect, not a retrieval defect, and no existing "
        "metric could surface it: strict recall scores both editions purely on "
        "string overlap with whichever document the eval author happened to pick.",
        "",
        "Fixing it means re-pointing gold at the current edition wherever the "
        "corpus states one, and regenerating probes from that text. That changes "
        "every historical number, so it belongs in a new eval-set version "
        "reported alongside the old, not a silent edit.",
        "",
        "## Per-question detail",
        "",
        "| qid | gold doc | current? | rule hit rank | cited current |",
        "|---|---|---|---|---|",
    ]
    for r in sorted(judged, key=lambda r: r["qid"]):
        gold_doc = questions[r["qid"]].gold[0].doc_id
        lines.append(
            f"| `{r['qid']}` | `{gold_doc}` | "
            f"{'yes' if reg.is_current(gold_doc) else '**no**'} | "
            f"{r['first_rule_hit_rank']} | "
            f"{'yes' if r['cited_current_edition'] else '**no**'} |"
        )

    OUT_MD = out_path(args.run)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"run={args.run}  n={n}")
    for k in (1, 5, 10):
        print(f"  k={k:<3} strict={strict[k]:.3f}  rule={rule[k]:.3f}  "
              f"gap=+{(rule[k]-strict[k])*100:.1f} pp")
    print(f"\n  judged for currency: {len(judged)}")
    print(f"  cited in-force edition:  {cited_current}")
    print(f"  cited superseded:        {len(judged)-cited_current}")
    print(f"  gold itself superseded:  {gold_superseded}")
    print(f"\n-> {OUT_MD}")


if __name__ == "__main__":
    main()
