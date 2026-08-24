"""Find the quality/latency knee of the reranker candidate pool.

    python scripts/13_latency_sweep.py --device cuda

Namaa costs ~4.6s/query at 30 candidates on GPU and drove end-to-end answer
latency to 99s on CPU. Reranking is O(candidates), so the pool size is the one
knob that trades accuracy for speed directly — but *how much* accuracy it costs
is an empirical question, and the deployment decision should not be a guess.

Reuses the shared-pool trick: retrieve once at the maximum pool size, then
truncate. Every arm therefore re-scores a prefix of the identical candidate
list, so pool size is the only variable.

Run on the large slice (n=398): the differences here are expected to be small,
and the curated set cannot resolve small differences.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.evaluation.metrics import score_question
from arabic_legal_rag.evaluation.significance import bootstrap_ci, paired_bootstrap
from arabic_legal_rag.indexing.store import ChunkStore
from arabic_legal_rag.retrieval.rerank import CrossEncoderReranker
from arabic_legal_rag.retrieval.retriever import RetrievedChunk, Retriever

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

POOL_SIZES = [30, 20, 15, 10, 5]
TOP_K = 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--embed-device", default="cpu")
    ap.add_argument("--eval-set", default="eval_set_lookup_large.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default=C.SHIPPED.name,
                    help="named pipeline config (see config.CONFIGS); "
                         "use improved_gate for the Arabic-native encoder")
    args = ap.parse_args()

    questions = [
        q for q in read_eval_set(C.EVAL_DIR / args.eval_set)
        if q.question_type == "retrievable"
    ]
    if args.limit:
        questions = questions[: args.limit]

    max_pool = max(POOL_SIZES)
    cfg = C.get_config(args.config)
    store = ChunkStore.load(cfg)
    retriever = Retriever(
        store,
        C.RetrievalConfig(mode="hybrid", use_reranker=False, top_k=max_pool,
                          candidate_k=cfg.retrieval.candidate_k),
        embed_device=args.embed_device,
    )

    print(f"{len(questions)} questions; building pools (top-{max_pool}) ...")
    pools = [retriever.retrieve(q.question) for q in questions]

    reranker = CrossEncoderReranker(model_name=cfg.rerank_model, device=args.device)
    print(f"reranker on {reranker.device}\n")

    rows: dict[int, dict] = {}
    per_q: dict[int, list] = {}

    for pool_size in POOL_SIZES:
        results = []
        t0 = time.time()
        for pool, q in zip(pools, questions):
            candidates = pool[:pool_size]
            if not candidates:
                results.append(score_question(q, [], k_max=TOP_K))
                continue
            logits = reranker.score(
                q.question, [h.chunk.embed_text() for h in candidates]
            )
            order = np.argsort(-logits)[:TOP_K]
            hits = [
                RetrievedChunk(
                    chunk=candidates[i].chunk, position=candidates[i].position,
                    score=float(logits[i]), score_type="rerank",
                    dense_score=candidates[i].dense_score,
                    bm25_score=candidates[i].bm25_score,
                    rerank_score=float(logits[i]),
                    arm_ranks=candidates[i].arm_ranks,
                )
                for i in order
            ]
            results.append(score_question(q, hits, k_max=TOP_K))
        elapsed = (time.time() - t0) / len(questions)

        per_q[pool_size] = results
        r1 = sum(1.0 for r in results if r.first_hit_rank == 1) / len(results)
        r5 = sum(
            1.0 for r in results if r.first_hit_rank and r.first_hit_rank <= 5
        ) / len(results)
        mrr = sum(1.0 / r.first_hit_rank if r.first_hit_rank else 0.0
                  for r in results) / len(results)
        rows[pool_size] = {"recall@1": r1, "recall@5": r5, "MRR@10": mrr,
                           "ms_per_query": elapsed * 1000}
        print(f"  pool={pool_size:>2}  recall@1={r1:.3f}  recall@5={r5:.3f}  "
              f"MRR@10={mrr:.3f}  {elapsed*1000:.0f}ms/query")

    reranker.unload()

    # Compare every reduced pool against the full one — the question is not
    # "which is best" (30 will be) but "how much is lost, and is it detectable".
    full = per_q[max_pool]
    lines = [
        "# Reranker pool size — quality vs latency",
        "",
        f"Slice: **{len(questions)} questions** (`{args.eval_set}`), "
        f"reranker `{cfg.rerank_model}` on {args.device}.",
        "",
        "Retrieval runs once at the maximum pool size and each arm re-scores a "
        "prefix of the identical candidate list, so pool size is the only variable.",
        "",
        "| candidates | recall@1 | recall@5 | MRR@10 | ms/query | speedup |",
        "|---|---|---|---|---|---|",
    ]
    base_ms = rows[max_pool]["ms_per_query"]
    for pool_size in POOL_SIZES:
        r = rows[pool_size]
        lines.append(
            f"| {pool_size} | {r['recall@1']:.3f} | {r['recall@5']:.3f} | "
            f"{r['MRR@10']:.3f} | {r['ms_per_query']:.0f} | "
            f"{base_ms/r['ms_per_query']:.1f}x |"
        )

    lines += [
        "",
        f"## Cost of shrinking the pool (paired vs {max_pool} candidates)",
        "",
        "| candidates | recall@1 delta | 95% CI | verdict |",
        "|---|---|---|---|",
    ]
    for pool_size in POOL_SIZES:
        if pool_size == max_pool:
            continue
        cmp = paired_bootstrap(
            [1.0 if r.first_hit_rank == 1 else 0.0 for r in full],
            [1.0 if r.first_hit_rank == 1 else 0.0 for r in per_q[pool_size]],
        )
        # The shared verdict helper tests "is B better than A", which is the
        # wrong question here — shrinking the pool is expected to *lose*
        # accuracy and we want to know whether the loss is real. Judge by
        # whether the interval excludes zero, in either direction. Using the
        # one-sided p-value here labelled a clear -7.3 pp regression as "no
        # detectable loss", because a negative delta trivially fails a test for
        # improvement.
        if cmp.upper < 0:
            verdict = "**detectable loss**"
        elif cmp.lower > 0:
            verdict = "detectable gain"
        else:
            verdict = "no detectable difference"
        lines.append(
            f"| {pool_size} | {cmp.delta*100:+.1f} pp | "
            f"[{cmp.lower*100:+.1f}, {cmp.upper*100:+.1f}] | {verdict} |"
        )

    lines += ["", "## Point estimates", "", "| candidates | recall@1 |", "|---|---|"]
    for pool_size in POOL_SIZES:
        ci = bootstrap_ci(
            [1.0 if r.first_hit_rank == 1 else 0.0 for r in per_q[pool_size]]
        )
        lines.append(f"| {pool_size} | {ci.format()} |")

    out = C.REPORTS_DIR / "latency_sweep.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (C.RESULTS_DIR / "latency_sweep.json").write_text(
        json.dumps({"eval_set": args.eval_set, "model": cfg.rerank_model,
                    "device": args.device, "rows": rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
