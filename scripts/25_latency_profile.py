"""Where does a query's time actually go?

    python scripts/25_latency_profile.py --rerank-device cuda
    python scripts/25_latency_profile.py --rerank-device cuda --n 40

Breaks one query into its stages and reports the distribution over real eval
questions. The pool-size sweep (``13_latency_sweep.py``) answers "what does a
smaller pool cost"; this answers the prior question — **which stage is worth
attacking at all**. Optimising the wrong stage is the default outcome of guessing.

Also reports the reranker's *padding waste*: batches are padded to their longest
member, so a single long chunk sharing a batch with short ones makes every pair
in that batch cost as much as the longest. That is compute spent on padding
tokens, and it is recoverable without touching quality.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.indexing.store import ChunkStore
from arabic_legal_rag.retrieval.retriever import Retriever

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

OUT_MD = C.REPORTS_DIR / "latency_profile.md"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.SHIPPED.name)
    ap.add_argument("--device", default="cpu", help="query embedding device")
    ap.add_argument("--rerank-device", default="cuda")
    ap.add_argument("--eval-set", default="eval_set_current.jsonl")
    ap.add_argument("--n", type=int, default=30, help="queries to profile")
    args = ap.parse_args()

    cfg = C.get_config(args.config)
    questions = [
        q for q in read_eval_set(C.EVAL_DIR / args.eval_set)
        if q.question_type == "retrievable"
    ][: args.n]

    store = ChunkStore.load(cfg)
    r = Retriever(store, cfg.retrieval, embed_device=args.device,
                  rerank_device=args.rerank_device)

    # Warm both models so the first query does not pay one-off load cost.
    _ = r.retrieve(questions[0].question)
    print(f"config={cfg.name}  embed={args.device}  rerank={args.rerank_device}")
    print(f"profiling {len(questions)} queries ...\n")

    stages: dict[str, list[float]] = {
        "embed_query": [], "dense_search": [], "bm25_search": [],
        "rerank": [], "other": [], "total": [],
    }
    pad_waste: list[float] = []
    cand_k = max(cfg.retrieval.candidate_k, cfg.retrieval.top_k)

    tok = r.reranker.tokenizer
    for q in questions:
        t_all = time.perf_counter()

        t = time.perf_counter()
        r.embedder.encode_query(q.question)
        stages["embed_query"].append(time.perf_counter() - t)

        t = time.perf_counter()
        dense = r._dense_arm(q.question, cand_k)
        stages["dense_search"].append(time.perf_counter() - t)

        t = time.perf_counter()
        r._sparse_arm(q.question, cand_k)
        stages["bm25_search"].append(time.perf_counter() - t)

        # Reranking, measured on the pool the real pipeline would score.
        passages = [
            store.get(p).embed_text() for p, _ in dense[: cfg.retrieval.rerank_candidates]
        ]
        t = time.perf_counter()
        r.reranker.score(q.question, passages)
        stages["rerank"].append(time.perf_counter() - t)

        # Padding waste, measured both ways: tokens actually needed against
        # tokens computed, batch by batch, in arrival order and length order.
        lens = [len(tok(q.question, p)["input_ids"]) for p in passages]
        bs = 16

        def computed(order: list[int]) -> int:
            ls = [lens[i] for i in order]
            return sum(
                max(ls[i:i + bs]) * len(ls[i:i + bs]) for i in range(0, len(ls), bs)
            )

        real = sum(lens)
        arrival = computed(list(range(len(lens))))
        by_len = computed(sorted(range(len(lens)), key=lambda i: lens[i]))
        pad_waste.append((1.0 - real / max(1, arrival), 1.0 - real / max(1, by_len)))

        stages["total"].append(time.perf_counter() - t_all)

    for k in ("embed_query", "dense_search", "bm25_search", "rerank"):
        pass
    med = {k: statistics.median(v) for k, v in stages.items() if v}
    accounted = sum(med[k] for k in ("embed_query", "dense_search", "bm25_search", "rerank"))
    med["other"] = max(0.0, med["total"] - accounted)

    order = ["embed_query", "dense_search", "bm25_search", "rerank", "other"]
    lines = [
        "# Latency profile — which stage is worth attacking",
        "",
        f"Config `{cfg.name}`, {len(questions)} queries, embedding on "
        f"`{args.device}`, cross-encoder on `{args.rerank_device}`, "
        f"pool {cfg.retrieval.rerank_candidates}.",
        "",
        "| stage | median | share of query |",
        "|---|---|---|",
    ]
    print(f"{'stage':<16} {'median':>10} {'share':>8}")
    for k in order:
        share = med[k] / med["total"] * 100
        lines.append(f"| `{k}` | {med[k]*1000:.0f} ms | {share:.1f}% |")
        print(f"{k:<16} {med[k]*1000:>8.0f}ms {share:>7.1f}%")
    lines.append(f"| **total** | **{med['total']*1000:.0f} ms** | 100% |")
    print(f"{'total':<16} {med['total']*1000:>8.0f}ms")

    w_arrival = statistics.median(w[0] for w in pad_waste)
    w_sorted = statistics.median(w[1] for w in pad_waste)
    lines += [
        "",
        "## Padding waste in the cross-encoder",
        "",
        "| batching order | tokens that are padding |",
        "|---|---|",
        f"| arrival order (was) | **{w_arrival*100:.0f}%** |",
        f"| length order (now) | **{w_sorted*100:.0f}%** |",
        "",
        "Batches pad to their longest member, so one 640-token chunk sharing a "
        "batch with short articles makes every pair in that batch cost as much as "
        "the longest. Grouping by length first recovers most of that **without "
        "changing a single score** — a cross-encoder logit depends only on its own "
        "(query, passage) pair, never on batch composition. The embedder had always "
        "done this; the reranker simply never did.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\npadding waste: arrival {w_arrival*100:.0f}%  ->  "
          f"length-sorted {w_sorted*100:.0f}%")
    print(f"-> {OUT_MD}")


if __name__ == "__main__":
    main()
