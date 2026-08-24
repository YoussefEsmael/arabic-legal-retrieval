"""Does morphological collapsing help Arabic legal retrieval? Measure, don't argue.

    python scripts/20_morphology_ablation.py

The lexical arm has always used prefix-only stripping (definite article and
single-letter clitics, no suffix removal). The stated reason was that legal
Arabic distinguishes words by their suffixes — ``عقوبة`` (a penalty) versus
``عقوبات`` (penalties, as in قانون العقوبات, the Penal Code) — so a suffix
stripper would merge terms the law keeps apart. That was an assumption, never
tested.

Four arms, each rebuilding BM25 over identical chunks so tokenisation is the
only variable:

    none    normalisation only
    prefix  strip ال and single-letter clitics          (the incumbent)
    root    strip prefixes *and* number/gender suffixes
    lemma   CAMeL Tools lemma, precomputed offline

Run on the 398-question lookup slice: its ~7 pp minimum detectable effect can
actually resolve a difference between tokenisers, where the 33-question curated
set (~24 pp) could not. BM25 is evaluated **alone**, not inside the hybrid, so
the effect is not diluted by the dense arm.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from arabic_legal_rag import config as C
from arabic_legal_rag.arabic import load_lemma_map, tokenize
from arabic_legal_rag.chunking.base import read_chunks
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.evaluation.metrics import score_question
from arabic_legal_rag.evaluation.significance import bootstrap_ci, paired_bootstrap
from arabic_legal_rag.indexing.sparse import build_bm25
from arabic_legal_rag.retrieval.retriever import RetrievedChunk

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

MODES = ["none", "prefix", "root", "lemma"]
INCUMBENT = "prefix"
TOP_K = 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", default="eval_set_lookup_large.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if not load_lemma_map():
        print("⚠ lemma_map.json missing — the `lemma` arm will fall back to prefix.\n"
              "  Build it first: conda activate camel && "
              "python scripts/19_build_lemma_map.py\n")

    questions = [
        q for q in read_eval_set(C.EVAL_DIR / args.eval_set)
        if q.question_type == "retrievable"
    ]
    if args.limit:
        questions = questions[: args.limit]

    chunks = read_chunks(C.SHIPPED.chunks_path)
    texts = [c.embed_text() for c in chunks]
    chunk_ids = [c.chunk_id for c in chunks]
    print(f"{len(questions)} questions over {len(chunks):,} chunks\n")

    per_mode: dict[str, list] = {}
    stats: dict[str, dict] = {}

    for mode in MODES:
        print(f"[{mode}] building BM25 ...")
        t0 = time.time()
        # `build_bm25` tokenises internally with the default mode, so patch the
        # module-level tokenizer for the duration of this arm.
        import arabic_legal_rag.indexing.sparse as sparse_mod

        original = sparse_mod.tokenize
        sparse_mod.tokenize = lambda t, _m=mode: tokenize(t, mode=_m)
        try:
            index = build_bm25(texts, chunk_ids)
        finally:
            sparse_mod.tokenize = original
        build_s = time.time() - t0

        results = []
        t0 = time.time()
        for q in questions:
            sparse_mod.tokenize = lambda t, _m=mode: tokenize(t, mode=_m)
            try:
                hits = index.search(q.question, k=TOP_K)
            finally:
                sparse_mod.tokenize = original
            retrieved = [
                RetrievedChunk(
                    chunk=chunks[pos], position=pos, score=score, score_type="bm25"
                )
                for pos, score in hits
            ]
            results.append(score_question(q, retrieved, k_max=TOP_K))
        query_ms = (time.time() - t0) / len(questions) * 1000

        per_mode[mode] = results
        n = len(results)
        stats[mode] = {
            "recall@1": sum(1 for r in results if r.first_hit_rank == 1) / n,
            "recall@5": sum(
                1 for r in results if r.first_hit_rank and r.first_hit_rank <= 5
            ) / n,
            "recall@10": sum(1 for r in results if r.first_hit_rank) / n,
            "mrr@10": sum(
                1 / r.first_hit_rank if r.first_hit_rank else 0.0 for r in results
            ) / n,
            "vocab": len(index.vocab),
            "build_s": round(build_s, 1),
            "query_ms": round(query_ms, 2),
        }
        s = stats[mode]
        print(f"  recall@1={s['recall@1']:.3f}  recall@5={s['recall@5']:.3f}  "
              f"MRR@10={s['mrr@10']:.3f}  vocab={s['vocab']:,}  "
              f"{s['query_ms']:.1f}ms/query")

    # ------------------------------------------------------------------
    lines = [
        "# Morphological collapsing — does it help Arabic legal retrieval?",
        "",
        f"Slice: **{len(questions)} questions** (`{args.eval_set}`), BM25 evaluated "
        "**alone** over identical chunks so tokenisation is the only variable. "
        "Measured on the large slice because its ~7 pp minimum detectable effect can "
        "resolve tokeniser differences that the 33-question curated set (~24 pp) "
        "cannot.",
        "",
        "| mode | recall@1 | recall@5 | recall@10 | MRR@10 | vocabulary | ms/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        s = stats[mode]
        mark = "**" if mode == INCUMBENT else ""
        lines.append(
            f"| {mark}`{mode}`{mark} | {s['recall@1']:.3f} | {s['recall@5']:.3f} | "
            f"{s['recall@10']:.3f} | {s['mrr@10']:.3f} | {s['vocab']:,} | "
            f"{s['query_ms']:.1f} |"
        )

    lines += [
        "",
        f"## Paired comparison against the incumbent (`{INCUMBENT}`)",
        "",
        "| mode | recall@1 delta | 95% CI | verdict |",
        "|---|---|---|---|",
    ]
    base = [1.0 if r.first_hit_rank == 1 else 0.0 for r in per_mode[INCUMBENT]]
    verdicts = {}
    for mode in MODES:
        if mode == INCUMBENT:
            continue
        arm = [1.0 if r.first_hit_rank == 1 else 0.0 for r in per_mode[mode]]
        cmp = paired_bootstrap(base, arm)
        if cmp.upper < 0:
            verdict = "**worse**"
        elif cmp.lower > 0:
            verdict = "**better**"
        else:
            verdict = "no detectable difference"
        verdicts[mode] = (cmp, verdict)
        lines.append(
            f"| `{mode}` | {cmp.delta*100:+.1f} pp | "
            f"[{cmp.lower*100:+.1f}, {cmp.upper*100:+.1f}] | {verdict} |"
        )

    lines += ["", "## Point estimates with intervals", "",
              "| mode | recall@1 |", "|---|---|"]
    for mode in MODES:
        ci = bootstrap_ci([1.0 if r.first_hit_rank == 1 else 0.0 for r in per_mode[mode]])
        lines.append(f"| `{mode}` | {ci.format()} |")

    out = C.REPORTS_DIR / "morphology_ablation.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (C.RESULTS_DIR / "morphology_ablation.json").write_text(
        json.dumps({"eval_set": args.eval_set, "n": len(questions), "stats": stats},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
