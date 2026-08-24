"""Day 4-6: faithfulness scoring, plus a validation of the judge itself.

    python scripts/07_eval_generation.py --calibrate-judge   # validate the judge first
    python scripts/07_eval_generation.py --answers           # score the agent's answers

Run the judge calibration before trusting any faithfulness number. It builds
answers whose faithfulness is known by construction — verbatim-from-context
(faithful) versus the same text with a negation inserted, a number altered, an
actor swapped, or an unsupported sentence appended (unfaithful) — and reports how
often the judge catches each. A faithfulness score from an unvalidated judge is
a number with no error bar.

Both stages call Ollama and are GPU-bound; run them one at a time.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys

from arabic_legal_rag import config as C
from arabic_legal_rag.agent.graph import LegalAgent
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.evaluation.judge import (
    build_calibration_set,
    judge_faithfulness,
    run_calibration,
    write_jsonl,
)
from arabic_legal_rag.llm import get_llm

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def calibrate_judge(n: int) -> None:
    from arabic_legal_rag.evaluation.seed import build_seed_bank

    seeds = [s for s in build_seed_bank() if s.anchored and len(s.article_text) > 400]
    passages = [
        (f"ما الذي تنص عليه المادة {s.article_no} من {s.law_title}؟", s.article_text)
        for s in seeds[:n]
    ]
    cases = build_calibration_set(passages, n=n)
    print(f"Built {len(cases)} calibration cases "
          f"({sum(c.is_faithful for c in cases)} faithful, "
          f"{sum(not c.is_faithful for c in cases)} corrupted)")

    llm = get_llm(C.JUDGE_MODEL)
    if not llm.is_available():
        raise SystemExit(f"judge model {llm.model} unavailable in Ollama")

    print("Running judge ...")
    calibration, rows = run_calibration(llm, cases)

    write_jsonl(rows, C.RESULTS_DIR / "judge_calibration_rows.jsonl")
    (C.RESULTS_DIR / "judge_calibration.json").write_text(
        json.dumps(calibration.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n  detection recall (catches corrupted answers): "
          f"{calibration.detection_recall*100:.0f}%")
    print(f"  false-flag rate (wrongly flags faithful answers): "
          f"{calibration.false_flag_rate*100:.0f}%")
    for kind, rate in sorted(calibration.per_corruption.items()):
        print(f"    {kind:<14} {rate*100:.0f}% caught")

    lines = [
        "# Validating the LLM-as-judge",
        "",
        "The judge is the same Qwen2.5-7B that writes the answers — the $0 / 6GB"
        " constraints rule out a larger independent judge. Rather than only"
        " disclosing that, this measures what it costs.",
        "",
        "Faithful cases are answers copied verbatim out of the context. Unfaithful"
        " cases are those same answers with one meaning-changing corruption"
        " applied, so the label is known by construction rather than annotated.",
        "",
        f"- Cases: **{calibration.n_cases}**",
        f"- Detection recall (corrupted answers correctly flagged): "
        f"**{calibration.detection_recall*100:.0f}%**",
        f"- False-flag rate (faithful answers wrongly flagged): "
        f"**{calibration.false_flag_rate*100:.0f}%**",
        "",
        "## Detection by corruption type",
        "",
        "| corruption | caught |",
        "|---|---|",
    ]
    for kind, rate in sorted(calibration.per_corruption.items()):
        lines.append(f"| {kind} | {rate*100:.0f}% |")
    lines += [
        "",
        "Read the per-type row before reading any faithfulness score: the judge is"
        " far better at some corruptions than others, and the faithfulness number"
        " inherits exactly those blind spots.",
    ]
    (C.REPORTS_DIR / "judge_validation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"\n  -> {C.REPORTS_DIR / 'judge_validation.md'}")


def score_answers(
    limit: int | None,
    device: str,
    cfg: C.PipelineConfig,
    eval_set: str = "eval_set_full.jsonl",
) -> None:
    # Defaults to the full set, like every other scored script. It previously
    # read the 33-question set, so the faithfulness number was measured on a
    # different population than the retrieval numbers beside it.
    path = C.EVAL_DIR / eval_set
    if not path.exists():
        path = C.EVAL_DIR / "eval_set.jsonl"
    print(f"eval set: {path.name}   config: {cfg.name}   encoder: {cfg.embed_model}")
    questions = read_eval_set(path)
    questions = [q for q in questions if q.question_type == "retrievable"]
    if limit:
        questions = questions[:limit]

    agent = LegalAgent.from_config(cfg, embed_device=device)
    judge = get_llm(C.JUDGE_MODEL)

    rows = []
    print(f"Answering + judging {len(questions)} questions ...")
    for i, q in enumerate(questions, start=1):
        result = agent.answer(q.question)
        contexts = [s["text"] for s in result.sources]
        faith = (
            judge_faithfulness(judge, q.question, result.answer, contexts)
            if contexts and not result.refused
            else None
        )
        rows.append(
            {
                "qid": q.qid,
                "question": q.question,
                "answer": result.answer,
                "refused": result.refused,
                "route": result.route,
                "gate": result.gate,
                "n_sources": len(result.sources),
                "citations": [s["citation"] for s in result.sources],
                "faithfulness": faith.to_dict() if faith else None,
                "latency_s": round(result.latency_s, 2),
            }
        )
        score = faith.score if faith else float("nan")
        print(f"  [{i}/{len(questions)}] faith={score:.2f} "
              f"refused={result.refused} {result.latency_s:.1f}s")

    write_jsonl(rows, C.RESULTS_DIR / "generation_eval.jsonl")

    scores = [
        r["faithfulness"]["score"]
        for r in rows
        if r["faithfulness"] and r["faithfulness"]["score"] is not None
    ]
    refused = sum(r["refused"] for r in rows)
    summary = {
        "n_questions": len(rows),
        "n_refused": refused,
        "n_judged": len(scores),
        "mean_faithfulness": round(st.mean(scores), 4) if scores else None,
        "median_faithfulness": round(st.median(scores), 4) if scores else None,
        "fully_faithful_share": (
            round(sum(1 for s in scores if s >= 0.999) / len(scores), 4) if scores else None
        ),
        "mean_latency_s": round(st.mean([r["latency_s"] for r in rows]), 2),
    }
    (C.RESULTS_DIR / "generation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n  mean faithfulness: {summary['mean_faithfulness']}")
    print(f"  fully faithful:    {summary['fully_faithful_share']}")
    print(f"  refused:           {refused}/{len(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate-judge", action="store_true")
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--n", type=int, default=24, help="judge calibration cases")
    ap.add_argument("--limit", type=int, default=None, help="cap questions scored")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-set", default="eval_set_full.jsonl",
                    help="filename under data/eval/")
    ap.add_argument("--config", default=C.SHIPPED.name,
                    help="named pipeline config (see config.CONFIGS); "
                         "use improved_gate for the Arabic-native encoder")
    args = ap.parse_args()

    if not (args.calibrate_judge or args.answers):
        ap.error("pass --calibrate-judge and/or --answers")
    if args.calibrate_judge:
        calibrate_judge(args.n)
    if args.answers:
        score_answers(
            args.limit, args.device, C.get_config(args.config), args.eval_set
        )


if __name__ == "__main__":
    main()
