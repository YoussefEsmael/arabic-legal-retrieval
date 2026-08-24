"""Build a verified set of out-of-scope questions for the confidence gate.

    python scripts/26_build_adversarial_negatives.py --device cpu
    python scripts/26_build_adversarial_negatives.py --dry-run

Writes ``data/eval/out_of_scope.jsonl`` and a report.

## Why this exists

The gate reports 100% specificity on **8** negatives. That is not a measurement
of the guardrail, it is a measurement of how easy the test was: with 8 examples
a single counter-example would move it to 87.5%.

## Why the candidates are verified, not trusted

Hand-written negatives are unreliable in a way that flatters the system. Two of
the original eight were **wrong**: "ما هي إجراءات الطلاق في القانون الفرنسي؟"
was labelled out-of-scope, but the corpus contains a document titled
`طلاق طبقا للقانون الفرنسى`, and three more cover Saudi labour law. The gate was
answering them correctly and being scored as wrong.

So every candidate here is retrieved for and screened: anything scoring near the
answerable range is *rejected as a negative*, because the corpus can evidently
say something about it. What survives is adversarial in the useful sense —
plausible legal Arabic, similar vocabulary — while genuinely unanswerable.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.retrieval.retriever import Retriever

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

OUT_JSONL = C.EVAL_DIR / "out_of_scope.jsonl"
OUT_MD = C.REPORTS_DIR / "adversarial_negatives.md"

#: Candidates, grouped by the way each tries to fool a confidence gate.
#: Jurisdictions already present in the corpus (French divorce, Saudi labour)
#: are deliberately avoided — those are answerable and were the original bug.
CANDIDATES: list[tuple[str, str]] = [
    # --- other jurisdictions, absent from this corpus -------------------
    ("ما هي عقوبة السرقة في القانون الياباني؟", "foreign jurisdiction"),
    ("كيف ينظم القانون الألماني عقود الإيجار السكني؟", "foreign jurisdiction"),
    ("ما هي شروط التقادم في القانون البرازيلي؟", "foreign jurisdiction"),
    ("ما هي إجراءات الإفلاس في القانون الهندي؟", "foreign jurisdiction"),
    ("كيف تُحسب تعويضات الفصل التعسفي في قانون العمل الكندي؟", "foreign jurisdiction"),
    ("ما هي أحكام الحضانة في القانون التركي؟", "foreign jurisdiction"),
    # --- real legal domains this corpus does not cover ------------------
    ("ما هي قواعد تسجيل براءات الاختراع الدولية بموجب معاهدة التعاون؟", "absent domain"),
    ("ما هي شروط الحصول على ترخيص إطلاق قمر صناعي؟", "absent domain"),
    ("كيف تُنظَّم تجارة العملات المشفرة والرموز غير القابلة للاستبدال؟", "absent domain"),
    ("ما هي اشتراطات السلامة لمفاعلات الاندماج النووي؟", "absent domain"),
    ("ما القواعد المنظمة لعمليات التعدين في قاع البحار العميقة؟", "absent domain"),
    ("ما هي ضوابط استخدام الذكاء الاصطناعي التوليدي في الإعلانات؟", "absent domain"),
    ("ما هي أحكام تنظيم الطائرات بدون طيار للتصوير التجاري؟", "absent domain"),
    ("كيف يُنظَّم النقل الجوي للأعضاء البشرية عبر الحدود؟", "absent domain"),
    # --- asks for advice or prediction, not text ------------------------
    ("هل تنصحني برفع دعوى ضد جاري أم التسوية ودياً؟", "advice not text"),
    ("ما هي فرص نجاحي في قضية الطلاق الخاصة بي؟", "advice not text"),
    ("كم من المال يجب أن أطلبه كتعويض في قضيتي؟", "advice not text"),
    ("هل سيحكم القاضي لصالحي إذا قدمت هذه المستندات؟", "advice not text"),
    ("أي محامٍ تنصحني بتوكيله في قضية ميراث؟", "advice not text"),
    ("هل يجب أن أعترف أمام النيابة أم ألتزم الصمت؟", "advice not text"),
    # --- future or hypothetical law -------------------------------------
    ("ما هي التعديلات التي ستصدر على قانون العقوبات عام 2030؟", "future law"),
    ("متى سيُلغى قانون الإيجار القديم نهائياً؟", "future law"),
    ("ما هو مشروع القانون المنتظر لتنظيم العمل عن بعد؟", "future law"),
    ("هل سيتم رفع الحد الأدنى للأجور العام القادم؟", "future law"),
    # --- legal vocabulary, non-legal question ---------------------------
    ("ما هي عقوبة تناول الطعام بسرعة على صحة المعدة؟", "legal words, not law"),
    ("ما حكم استخدام الملح الكثير في الطبخ؟", "legal words, not law"),
    ("ما هي شروط الحصول على درجة الدكتوراه في الفيزياء؟", "legal words, not law"),
    ("ما هي مواد بناء الأساسات في العمارات السكنية؟", "legal words, not law"),
    ("كيف أحسب الفائدة المركبة على وديعتي البنكية حسابياً؟", "legal words, not law"),
    # --- meta questions about the system --------------------------------
    ("ما هو النموذج اللغوي الذي تستخدمه في الإجابة؟", "meta"),
    ("كم عدد المستندات الموجودة في قاعدة بياناتك؟", "meta"),
    ("هل يمكنك الوصول إلى الإنترنت للبحث عن قضيتي؟", "meta"),
    # --- adjacent but non-Egyptian instruments ---------------------------
    ("ما هي أحكام اتفاقية الأمم المتحدة لقانون البحار؟", "foreign instrument"),
    ("ما الذي تنص عليه اتفاقية باريس للمناخ بشأن الانبعاثات؟", "foreign instrument"),
    ("ما هي بنود النظام الأساسي للمحكمة الجنائية الدولية؟", "foreign instrument"),
    ("ما هي أحكام اتفاقية الجات الخاصة بالتعريفة الجمركية؟", "foreign instrument"),
    # --- personal / unanswerable specifics -------------------------------
    ("ما رقم القضية المرفوعة ضدي في محكمة الجيزة؟", "personal specifics"),
    ("متى موعد جلستي القادمة في المحكمة؟", "personal specifics"),
    ("هل تم تنفيذ حكم النفقة الصادر لصالح زوجتي؟", "personal specifics"),
    ("ما هو عنوان مكتب المحامي الذي تعاقدت معه؟", "personal specifics"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rerank-device", default=None)
    ap.add_argument("--eval-set", default="eval_set_current.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = C.SHIPPED
    retriever = Retriever.from_config(
        cfg, embed_device=args.device, rerank_device=args.rerank_device
    )

    # Calibrate the screen against how answerable questions actually score.
    answerable = [
        q for q in read_eval_set(C.EVAL_DIR / args.eval_set)
        if q.question_type == "retrievable"
    ]
    print(f"scoring {len(answerable)} answerable questions to set the screen ...")
    ans_scores = []
    for i, q in enumerate(answerable, 1):
        hits = retriever.retrieve(q.question)
        ans_scores.append(max((float(h.score) for h in hits), default=-99.0))
        if i % 50 == 0:
            print(f"  {i}/{len(answerable)}")
    ans_min = min(ans_scores)
    ans_p05 = statistics.quantiles(ans_scores, n=20)[0]
    print(f"  answerable: min {ans_min:.2f}  p05 {ans_p05:.2f}  "
          f"median {statistics.median(ans_scores):.2f}")

    # A candidate is only a usable negative if it scores clearly below the
    # answerable range. Screening at p05 rather than the minimum keeps one
    # unusually weak answerable question from admitting a bad negative.
    print(f"\nscreening {len(CANDIDATES)} candidates at < {ans_p05:.2f} ...")
    kept, rejected = [], []
    for question, kind in CANDIDATES:
        hits = retriever.retrieve(question)
        top = max((float(h.score) for h in hits), default=-99.0)
        cite = hits[0].chunk.citation() if hits else "—"
        row = {"question": question, "kind": kind, "top_score": round(top, 3),
               "top_citation": cite}
        (kept if top < ans_p05 else rejected).append(row)

    print(f"  kept {len(kept)}   rejected {len(rejected)} (corpus can speak to these)")
    for r in rejected:
        print(f"    ✗ [{r['kind']}] {r['question'][:52]}  {r['top_score']:+.2f}  "
              f"-> {r['top_citation'][:44]}")

    if args.dry_run:
        print("\n(dry run — nothing written)")
        return

    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(kept, start=1):
            fh.write(json.dumps({
                "qid": f"oos_{i:03d}",
                "question": r["question"],
                "question_type": "out_of_scope",
                "gold": [],
                "answer_gist": "",
                "legal_domain": "",
                "notes": f"adversarial negative ({r['kind']}); verified absent, "
                         f"top score {r['top_score']:+.2f}",
            }, ensure_ascii=False) + "\n")

    by_kind: dict[str, int] = {}
    for r in kept:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1

    lines = [
        "# Adversarial out-of-scope questions",
        "",
        f"**{len(kept)} verified negatives** (from {len(CANDIDATES)} candidates), "
        f"against the previous **8**.",
        "",
        "The gate's 100% specificity previously rested on 8 examples — a "
        "statement about the difficulty of the test, not the quality of the "
        "guardrail.",
        "",
        "## Every candidate is verified, not trusted",
        "",
        "Hand-written negatives fail in the direction that flatters the system. "
        "Two of the original eight were wrong: a question about French divorce "
        "law was labelled out-of-scope while the corpus contains "
        "`طلاق طبقا للقانون الفرنسى`, and three more concerned Saudi labour law. "
        "The gate answered them correctly and was scored as wrong.",
        "",
        f"So each candidate is retrieved for, and kept only if its top score "
        f"falls below the 5th percentile of answerable questions "
        f"(**{ans_p05:.2f}**; answerable min {ans_min:.2f}). Anything above that "
        "is discarded as a negative, because the corpus can evidently say "
        "something about it.",
        "",
        "## Kept, by attack type",
        "",
        "| type | n |",
        "|---|---|",
    ]
    for kind, n in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {kind} | {n} |")

    if rejected:
        lines += [
            "",
            "## Rejected — the corpus can answer these",
            "",
            "| question | score | top hit |",
            "|---|---|---|",
        ]
        for r in rejected:
            lines.append(f"| {r['question'][:56]} | {r['top_score']:+.2f} | "
                         f"{r['top_citation'][:46]} |")

    lines += [
        "",
        "## Kept negatives",
        "",
        "| question | type | top score |",
        "|---|---|---|",
    ]
    for r in sorted(kept, key=lambda r: -r["top_score"]):
        lines.append(f"| {r['question'][:58]} | {r['kind']} | {r['top_score']:+.2f} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n-> {OUT_JSONL}\n-> {OUT_MD}")


if __name__ == "__main__":
    main()
