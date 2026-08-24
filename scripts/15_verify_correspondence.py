"""Verify that drafted questions actually, specifically match their gold article.

    python scripts/15_verify_correspondence.py

Runs in three stages, and stops meaning anything if stage 1 is skipped:

1. **Calibrate the checker.** Build known-label pairs (a question with its real
   article = should match; the same question with an unrelated article from a
   different domain = should not) and measure how often the checker gets them
   right. An unvalidated correctness check is worse than none — it launders a
   false sense of rigor onto exactly the question ("are these really the right
   answers?") it exists to settle.
2. **Apply it to every candidate question** — both the new domain slice and,
   retroactively, the original 33 criminal-law questions, which had never been
   checked this way either.
3. **Report what got flagged**, with the article text alongside the question so
   a human can read the actual disagreement rather than trust a bare score.

This checks for *ambiguous or wrong article assignment*, a different failure
from lexical leakage (checked at draft time) and from evidence-grounding
(checked by the separate faithfulness judge on generated answers).
"""

from __future__ import annotations

import json
import sys

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.correspondence import (
    build_calibration_cases,
    check_correspondence,
    run_calibration,
)
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.evaluation.domain_seed import DomainSeed
from arabic_legal_rag.evaluation.seed import build_seed_bank
from arabic_legal_rag.llm import get_llm

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DOMAIN_SEEDS_PATH = C.EVAL_DIR / "domain_seed_bank.jsonl"
CRIMINAL_EVAL_PATH = C.EVAL_DIR / "eval_set.jsonl"
DOMAIN_EVAL_PATH = C.EVAL_DIR / "eval_set_domains.jsonl"


def load_question_article_pairs() -> list[tuple[str, str, str, str]]:
    """Returns (qid, question, article_text, domain) for every retrievable
    question in both slices, resolved back to its gold article text."""
    pairs: list[tuple[str, str, str, str]] = []

    # Criminal-law slice: gold text lives in the fr3on seed bank.
    if CRIMINAL_EVAL_PATH.exists():
        seeds_by_id = {s.seed_id: s for s in build_seed_bank()}
        for q in read_eval_set(CRIMINAL_EVAL_PATH):
            if q.question_type != "retrievable" or not q.gold:
                continue
            seed_id = q.gold[0].seed_id
            seed = seeds_by_id.get(seed_id) if seed_id else None
            if seed and seed.article_text:
                pairs.append((q.qid, q.question, seed.article_text, "criminal_law"))

    # Domain slice: gold text lives in the corpus-derived seed bank.
    if DOMAIN_EVAL_PATH.exists() and DOMAIN_SEEDS_PATH.exists():
        dseeds_by_id = {
            json.loads(l)["seed_id"]: DomainSeed(**json.loads(l))
            for l in DOMAIN_SEEDS_PATH.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        for q in read_eval_set(DOMAIN_EVAL_PATH):
            if q.question_type != "retrievable" or not q.gold:
                continue
            seed_id = q.gold[0].seed_id
            dseed = dseeds_by_id.get(seed_id) if seed_id else None
            if dseed:
                pairs.append((q.qid, q.question, dseed.article_text, dseed.domain))

    return pairs


def main() -> None:
    pairs = load_question_article_pairs()
    if not pairs:
        raise SystemExit(
            "no question/article pairs found — run 04_build_evalset.py and/or "
            "14_build_domain_evalset.py --promote first"
        )
    print(f"loaded {len(pairs)} question/article pairs to check\n")

    llm = get_llm()
    if not llm.is_available():
        raise SystemExit(f"model {llm.model} unavailable in Ollama")

    # -- Stage 1: calibrate ------------------------------------------------
    print("Stage 1/3: calibrating the checker on known-label pairs ...")
    cal_input = [(q, a, d) for _, q, a, d in pairs]
    cal_cases = build_calibration_cases(cal_input, n=30)
    calibration, cal_rows = run_calibration(llm, cal_cases)

    print(f"  true positive rate (real pairs confirmed):    "
          f"{calibration.true_positive_rate*100:.0f}%")
    print(f"  true negative rate (mismatches rejected):     "
          f"{calibration.true_negative_rate*100:.0f}%")

    (C.RESULTS_DIR / "correspondence_calibration.json").write_text(
        json.dumps({"calibration": calibration.to_dict(), "cases": cal_rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # -- Stage 2: apply to every question -----------------------------------
    print(f"\nStage 2/3: checking all {len(pairs)} questions ...")
    rows = []
    for i, (qid, question, article, domain) in enumerate(pairs, start=1):
        result = check_correspondence(llm, question, article)
        rows.append({
            "qid": qid, "domain": domain, "question": question,
            "article_excerpt": article[:200],
            **result.to_dict(),
            "valid": result.valid,
        })
        if i % 20 == 0:
            print(f"  {i}/{len(pairs)}")

    flagged = [r for r in rows if not r["valid"]]
    print(f"\nStage 3/3: {len(rows)-len(flagged)}/{len(rows)} confirmed, "
          f"{len(flagged)} flagged for review")

    (C.RESULTS_DIR / "correspondence_check.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )

    lines = [
        "# Question-article correspondence verification",
        "",
        "Checks a different failure mode than leakage filtering or the faithfulness"
        " judge: whether a drafted question **specifically and unambiguously**"
        " matches the article it was drafted from, rather than being answerable"
        " (or equally answerable) by unrelated law.",
        "",
        "## Checker calibration",
        "",
        "Measured on known-label pairs before trusting it on real data — the same"
        " discipline as `judge_validation.md`. Positive cases pair a question with"
        " its real source article; negative cases pair the same question with an"
        " unrelated article from a *different* domain.",
        "",
        f"- True positive rate (real matches confirmed): "
        f"**{calibration.true_positive_rate*100:.0f}%**",
        f"- True negative rate (cross-domain mismatches rejected): "
        f"**{calibration.true_negative_rate*100:.0f}%**",
        "",
        "This measures whether the checker catches an *obvious* mismatch"
        " (different domain entirely). It does not measure near-miss detection —"
        " a question answered by a neighbouring article in the *same* law — which"
        " is a harder problem than this pass attempts.",
        "",
        "## Results",
        "",
        f"- Questions checked: **{len(rows)}**",
        f"- Confirmed (answers the question, specific to this article): "
        f"**{len(rows)-len(flagged)}**",
        f"- Flagged for review: **{len(flagged)}**",
        "",
        "## Flagged questions",
        "",
    ]
    for r in flagged:
        lines += [
            f"**`{r['qid']}`** ({r['domain']}) — {r['question']}",
            "",
            f"- checker: answers={r['answers']} specific={r['specific']}",
            f"- reason: {r['reason']}",
            f"- article excerpt: {r['article_excerpt'][:150]}...",
            "",
        ]

    out = C.REPORTS_DIR / "correspondence_check.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n-> {out}")
    print(f"-> {C.RESULTS_DIR / 'correspondence_check.jsonl'}")


if __name__ == "__main__":
    main()
