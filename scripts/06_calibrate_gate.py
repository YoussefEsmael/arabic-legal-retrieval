"""Day 5: calibrate the confidence gate against the eval set.

    python scripts/06_calibrate_gate.py

Retrieves for every eval question under the *improved* config, splits the top-1
reranker scores by whether the question is answerable from the corpus, and
sweeps thresholds for the best balanced separation. Writes the chosen threshold
to ``results/guardrail_calibration.json`` and a report to
``reports/guardrail.md``.

The threshold is deliberately not hard-coded anywhere: ``config.GuardrailConfig``
ships a placeholder and this script is what gives it a defensible value.
"""

from __future__ import annotations

import argparse
import json
import sys

from arabic_legal_rag import config as C
from arabic_legal_rag.agent.guardrail import calibrate
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.retrieval.retriever import Retriever

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

OUT_JSON = C.RESULTS_DIR / "guardrail_calibration.json"
OUT_MD = C.REPORTS_DIR / "guardrail.md"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rerank-device", default=None,
                    help="device for the cross-encoder that produces the gate signal")
    ap.add_argument("--min-sensitivity", type=float, default=0.85,
                    help="floor on answering answerable questions; stops the sweep "
                         "from choosing 'abstain always'")
    ap.add_argument("--extra-negatives", default="out_of_scope.jsonl",
                    help="additional verified out-of-scope questions "
                         "(see scripts/26_build_adversarial_negatives.py). "
                         "Kept in a separate file so adding negatives does "
                         "not change the retrieval eval set's fingerprint.")
    ap.add_argument("--eval-set", default="eval_set_full.jsonl",
                    help="filename under data/eval/")
    ap.add_argument("--config", default=C.SHIPPED.name,
                    help="named pipeline config (see config.CONFIGS); "
                         "use improved_gate for the Arabic-native encoder")
    args = ap.parse_args()

    eval_path = C.EVAL_DIR / args.eval_set
    if not eval_path.exists():
        raise SystemExit(f"{eval_path} missing")
    print(f"eval set: {eval_path.name}")
    questions = read_eval_set(eval_path)
    extra_path = C.EVAL_DIR / args.extra_negatives
    if extra_path.exists():
        extra = read_eval_set(extra_path)
        print(f'  + {len(extra)} verified negatives from {extra_path.name}')
        questions = questions + extra
    cfg = C.get_config(args.config)
    print(f"config: {cfg.name}   encoder: {cfg.embed_model}")
    if not cfg.guardrail_is_calibrated():
        print(f"  note: the shipped threshold ({cfg.guardrail.min_top_score:+.3f}) was "
              f"calibrated for\n        {cfg.guardrail.calibrated_for}\n"
              f"        but this run is {cfg.guardrail_provenance}.\n"
              f"        That is exactly what this script is for — recalibrating.")
    retriever = Retriever.from_config(
        cfg, embed_device=args.device, rerank_device=args.rerank_device
    )

    answerable: list[float] = []
    unanswerable: list[float] = []
    rows: list[dict] = []

    print(f"Scoring {len(questions)} questions under `{cfg.name}` ...")
    for q in questions:
        if q.question_type == "no_retrieval":
            continue
        hits = retriever.retrieve(q.question)
        # Max, not hits[0] — matches ConfidenceGate, which asks whether the
        # retrieved set contains anything relevant rather than whether the
        # first item is. In score-only mode RRF fixes the order, so the highest
        # cross-encoder logit is not necessarily at position 1.
        top = max((float(h.score) for h in hits), default=-99.0)
        rows.append({
            "qid": q.qid,
            "question_type": q.question_type,
            "top_score": top,
            "top_citation": hits[0].chunk.citation() if hits else None,
        })
        (answerable if q.question_type == "retrievable" else unanswerable).append(top)

    print(f"  answerable: n={len(answerable)} "
          f"min={min(answerable):.2f} median={sorted(answerable)[len(answerable)//2]:.2f} "
          f"max={max(answerable):.2f}")
    print(f"  unanswerable: n={len(unanswerable)} "
          f"min={min(unanswerable):.2f} median={sorted(unanswerable)[len(unanswerable)//2]:.2f} "
          f"max={max(unanswerable):.2f}")

    # Sanity-check the *labels* before trusting the calibration.
    #
    # This check earned its place: it flagged that "ما هي إجراءات الطلاق في
    # القانون الفرنسي؟" — hand-written as out-of-scope — retrieved a corpus
    # document titled "طلاق طبقا للقانون الفرنسى" and was in fact answerable.
    # A mislabelled negative silently caps the achievable specificity and makes
    # the guardrail look worse than it is.
    answerable_median = sorted(answerable)[len(answerable) // 2]
    suspects = [
        r for r in rows
        if r["question_type"] == "out_of_scope" and r["top_score"] >= answerable_median
    ]
    if suspects:
        print(f"\n  ⚠ {len(suspects)} out-of-scope question(s) scored at or above the "
              f"answerable median ({answerable_median:.2f}) — verify the label:")
        for r in suspects:
            print(f"      {r['qid']}  score={r['top_score']:.2f}  -> {r['top_citation']}")

    result = calibrate(
        answerable, unanswerable, min_precision_on_answerable=args.min_sensitivity
    )
    best = result.best_point
    print(f"\n  chosen threshold: {result.best_threshold:.3f}")
    print(f"    answers {best.sensitivity*100:.0f}% of answerable questions")
    print(f"    refuses {best.specificity*100:.0f}% of out-of-scope questions")

    OUT_JSON.write_text(
        json.dumps(
            {
                "config": cfg.name,
                # Provenance: a threshold is only valid for the encoder and
                # cross-encoder whose score distribution produced it.
                "calibrated_for": cfg.guardrail_provenance,
                "embed_model": cfg.embed_model,
                "rerank_model": cfg.rerank_model,
                "scorer": "reranker" if cfg.retrieval.use_reranker else "rrf",
                "min_sensitivity_floor": args.min_sensitivity,
                **result.to_dict(),
                "per_question": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Confidence gate calibration",
        "",
        f"Scorer: **cross-encoder logit** (`{cfg.rerank_model}`). "
        "RRF scores were not usable — being a function of ranks alone, the top-1 "
        "RRF score is near-identical for every query whether or not anything "
        "relevant was found, so there is nothing to threshold.",
        "",
        "## Score distributions",
        "",
        "| question class | n | min | median | max |",
        "|---|---|---|---|---|",
        f"| answerable from corpus | {len(answerable)} | {min(answerable):.2f} | "
        f"{sorted(answerable)[len(answerable)//2]:.2f} | {max(answerable):.2f} |",
        f"| out of scope | {len(unanswerable)} | {min(unanswerable):.2f} | "
        f"{sorted(unanswerable)[len(unanswerable)//2]:.2f} | {max(unanswerable):.2f} |",
        "",
        "## Chosen operating point",
        "",
        f"- Threshold: **{result.best_threshold:.3f}**",
        f"- Answers **{best.sensitivity*100:.0f}%** of answerable questions "
        f"(false-abstain rate {(1-best.sensitivity)*100:.0f}%)",
        f"- Refuses **{best.specificity*100:.0f}%** of out-of-scope questions",
        f"- Youden's J: {best.youden_j:.3f}",
        "",
        f"Selected by maximising Youden's J subject to sensitivity ≥ "
        f"{args.min_sensitivity:.2f}. Without that floor the sweep can score "
        "perfectly on specificity by refusing every question, which is a useless "
        "assistant that looks good on one metric.",
        "",
        "## Threshold sweep",
        "",
        "| threshold | answers answerable | refuses out-of-scope | J |",
        "|---|---|---|---|",
    ]
    for p in result.sweep[:: max(1, len(result.sweep) // 20)]:
        lines.append(
            f"| {p.threshold:.2f} | {p.sensitivity:.2f} | {p.specificity:.2f} | "
            f"{p.youden_j:.2f} |"
        )

    lines += [
        "",
        "## Per-question top-1 scores",
        "",
        "| qid | class | top score | top hit |",
        "|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: -r["top_score"]):
        cite = (r["top_citation"] or "—")[:60]
        lines.append(
            f"| `{r['qid']}` | {r['question_type']} | {r['top_score']:.2f} | {cite} |"
        )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n  -> {OUT_JSON}\n  -> {OUT_MD}")
    print(f"\nSet ALR_GATE_THRESHOLD={result.best_threshold:.3f} or update "
          f"config.GuardrailConfig.min_top_score")


if __name__ == "__main__":
    main()
