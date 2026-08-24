"""Day 4: run the retrieval experiment. This produces the repo's headline artifact.

    python scripts/05_run_eval.py                    # baseline vs improved
    python scripts/05_run_eval.py --ablation         # + isolate each change

The ablation matters more than the headline number. "Article chunking + hybrid +
reranking beats fixed + dense" is one data point with three variables moving at
once; running each change alone is what turns it into evidence about *which*
decision paid off.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.evaluation.runner import (
    RunResult,
    comparison_markdown,
    run_retrieval_eval,
)
from arabic_legal_rag.retrieval.retriever import Retriever

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

#: Default eval set. ``eval_set_full.jsonl`` combines the original 33 curated
#: criminal-law questions with 164 domain-diverse ones (personal status, civil,
#: labor, evidence, commercial, rent, civil procedure), giving 197 answerable
#: questions and a ~10 pp minimum detectable effect instead of ~24 pp.
DEFAULT_EVAL_SET = "eval_set_full.jsonl"


def variants(full: bool) -> list[C.PipelineConfig]:
    """Configurations to evaluate.

    The two named ones come from ``config.py`` so the README, the eval and the
    running demo cannot drift apart. The ablations decompose the difference.
    """
    # IMPROVED_PRIORS shares IMPROVED's index (same chunks, same embed model) —
    # nothing to build, so it runs unconditionally rather than behind the
    # store_meta.json check below, which exists for variants that need their
    # own index built first.
    # DEMO is evaluated alongside the eval config on purpose: it is what the
    # app actually serves (15-candidate pool, not 30), and quoting the eval
    # config's recall to a user of the demo would overstate what they get.
    configs = [C.BASELINE, C.IMPROVED, C.IMPROVED_PRIORS, C.DEMO]
    # Query-transform variants run only when their expansions have been
    # pre-generated; a missing cache would otherwise trigger 197 live LLM
    # calls mid-eval, competing with the cross-encoder for the same GPU.
    from arabic_legal_rag.retrieval.query_expansion import DEFAULT_CACHE
    if DEFAULT_CACHE.exists():
        configs += [C.IMPROVED_HYDE, C.IMPROVED_MULTIQUERY]
    # Alternative-encoder and enrichment variants join automatically once their
    # index has been built, so no flag has to be remembered at eval time.
    #
    # Keyed on ``store_meta.json`` rather than the directory: ``ChunkStore.build``
    # creates the directory before embedding starts, so a directory check would
    # pick up an index that is still hours from being written and fail — or
    # worse, load a partially written one.
    for variant in (C.IMPROVED_GATE, C.IMPROVED_CONTEXTUAL):
        if (variant.index_dir / "store_meta.json").exists():
            configs.append(variant)
    if not full:
        return configs

    return configs + [
        # Cross-encoder scores but does not reorder. This was the shipped
        # configuration under the previous reranker; kept so the reversal after
        # the model swap stays visible in the results table.
        C.IMPROVED_SCORE_ONLY,
        # Chunking alone: same retrieval as baseline, better boundaries.
        C.PipelineConfig(
            name="ablation_article_chunk_only",
            chunk=C.ChunkConfig(strategy="article"),
            retrieval=C.RetrievalConfig(mode="dense", use_reranker=False),
        ),
        # Hybrid alone: baseline chunking, both retrieval arms.
        C.PipelineConfig(
            name="ablation_hybrid_only",
            chunk=C.ChunkConfig(strategy="fixed"),
            retrieval=C.RetrievalConfig(mode="hybrid", use_reranker=False),
        ),
        # Article chunking + hybrid, no reranker — isolates the reranker's value.
        C.PipelineConfig(
            name="ablation_article_hybrid_norerank",
            chunk=C.ChunkConfig(strategy="article"),
            retrieval=C.RetrievalConfig(mode="hybrid", use_reranker=False),
        ),
        # Sparse only, article chunks — how far do keywords alone get you?
        C.PipelineConfig(
            name="ablation_bm25_only",
            chunk=C.ChunkConfig(strategy="article"),
            retrieval=C.RetrievalConfig(mode="bm25", use_reranker=False),
        ),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", action="store_true", help="also run single-change variants")
    ap.add_argument("--device", default="cpu", help="device for query embedding")
    ap.add_argument("--rerank-device", default=None,
                    help="device for the cross-encoder (default: same as --device). "
                         "Use cuda for the eval — reranking 30 candidates costs "
                         "~20s/query on CPU and well under 1s on GPU.")
    ap.add_argument("--eval-set", default=DEFAULT_EVAL_SET,
                    help="filename under data/eval/")
    args = ap.parse_args()

    eval_path = C.EVAL_DIR / args.eval_set
    if not eval_path.exists():
        raise SystemExit(f"{eval_path} missing — run scripts/04_build_evalset.py")

    questions = read_eval_set(eval_path)
    retrievable = [q for q in questions if q.question_type == "retrievable"]
    domains = Counter(q.legal_domain or "unknown" for q in retrievable)
    print(f"Eval set: {args.eval_set} — {len(questions)} questions "
          f"({len(retrievable)} retrievable) across {len(domains)} domains")
    for domain, n in domains.most_common():
        print(f"    {n:>4}  {domain}")
    print()

    # Stores are expensive to load; share one per chunking strategy.
    store_cache: dict[str, object] = {}
    runs: dict[str, RunResult] = {}

    for cfg in variants(args.ablation):
        print(f"[{cfg.name}] chunk={cfg.chunk.strategy} mode={cfg.retrieval.mode} "
              f"rerank={cfg.retrieval.use_reranker}")
        # Keyed by index_dir, not chunk slug: the contextual variant shares a
        # slug with `improved` (same chunks) but has its own index, so a
        # slug-keyed cache would hand it the wrong vectors.
        key = str(cfg.index_dir)
        if key not in store_cache:
            from arabic_legal_rag.indexing.store import ChunkStore

            store_cache[key] = ChunkStore.load(cfg)
        retriever = Retriever(
            store_cache[key],
            cfg.retrieval,
            embed_device=args.device,
            rerank_device=args.rerank_device,
        )

        run = run_retrieval_eval(cfg, questions, retriever=retriever, verbose=False,
                                 eval_set_name=args.eval_set)
        path = run.save()
        runs[cfg.name] = run

        m = run.retrieval
        print(f"    recall@1={m.recall_at_k[1]:.3f}  recall@5={m.recall_at_k[5]:.3f}  "
              f"recall@10={m.recall_at_k[10]:.3f}")
        print(f"    MRR@10={m.mrr_at_k[10]:.3f}  coverage={m.coverage:.3f}  "
              f"median_query={run.timing['median_query_s']}s")
        print(f"    -> {path}\n")

    md = comparison_markdown(runs["baseline"], runs["improved"])

    # Per-domain breakdown. Everything in this project — the reranker choice,
    # article chunking, lemmatisation, the gate threshold — was selected on
    # criminal-law questions. This table is where that tuning either
    # generalises or does not.
    domain_of = {q.qid: (q.legal_domain or "unknown") for q in questions}
    md += "\n## Per-domain breakdown\n\n"
    md += ("All tuning was done on criminal law; the remaining domains are effectively "
           "held out. A large gap here would mean the headline is optimistic.\n\n")
    md += "| domain | n | recall@1 | recall@5 | MRR@10 |\n|---|---|---|---|---|\n"

    by_domain: dict[str, list] = defaultdict(list)
    for r in runs["improved"].per_question:
        if r.question_type == "retrievable":
            by_domain[domain_of.get(r.qid, "unknown")].append(r)

    for domain, rows in sorted(by_domain.items(), key=lambda kv: -len(kv[1])):
        n = len(rows)
        r1 = sum(1 for r in rows if r.first_hit_rank == 1) / n
        r5 = sum(1 for r in rows if r.first_hit_rank and r.first_hit_rank <= 5) / n
        mrr = sum(1 / r.first_hit_rank if r.first_hit_rank else 0.0 for r in rows) / n
        md += f"| {domain} | {n} | {r1:.3f} | {r5:.3f} | {mrr:.3f} |\n"

    if args.ablation:
        md += "\n## Ablation — which change actually paid off\n\n"
        md += (
            "| configuration | chunking | retrieval | cross-encoder | recall@1 | "
            "recall@5 | MRR@10 | coverage | median query |\n"
        )
        md += "|---|---|---|---|---|---|---|---|---|\n"
        for name, run in runs.items():
            c = run.config
            r = c["retrieval"]
            if not r["use_reranker"]:
                ce = "off"
            elif r.get("rerank_for_ordering", True):
                ce = "reorders"
            else:
                ce = "scores only"
            md += (
                f"| `{name}` | {c['chunk']['strategy']} | {r['mode']} | {ce} | "
                f"{run.retrieval.recall_at_k[1]:.3f} | "
                f"{run.retrieval.recall_at_k[5]:.3f} | {run.retrieval.mrr_at_k[10]:.3f} | "
                f"{run.retrieval.coverage:.3f} | {run.timing['median_query_s']}s |\n"
            )

    out = C.REPORTS_DIR / "eval_results.md"
    out.write_text(md, encoding="utf-8")
    print(f"comparison -> {out}")


if __name__ == "__main__":
    main()
