"""Three-way reranker comparison on the large slice, with error bars.

    python scripts/12_compare_rerankers.py --device cuda

Compares cross-encoders on the query class where the current one is measurably
weakest — article-number lookups — using the 398-question large slice
(minimum detectable effect ~7 pp) rather than the 33-question curated set
(~24 pp), because the difference between two competent rerankers is smaller than
the curated set can resolve.

**Controlled by construction.** Retrieval runs *once*; the fused candidate pool
is cached and every model re-scores the identical pool. So the only thing that
varies between arms is the cross-encoder, and the paired bootstrap is paired on
genuinely identical inputs.

The "no reranker" control is included deliberately: the current model *loses* to
it on ordering, so beating the other cross-encoders is not the bar. Beating RRF
alone is.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.evaluation.metrics import score_question
from arabic_legal_rag.evaluation.significance import bootstrap_ci, paired_bootstrap
from arabic_legal_rag.indexing.store import ChunkStore
from arabic_legal_rag.retrieval.retriever import RetrievedChunk, Retriever

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

#: ``label -> hf id``. The first round tested v1-era models; the second adds the
#: modern multilingual cross-encoders.
#:
#: ``bge-reranker-v2-m3`` is the important omission from round one — round one
#: tested ``bge-reranker-base``, the weaker v1 model, and the conclusion
#: "bge loses to Namaa" was drawn from it. Namaa is architecturally identical to
#: v2-m3 (XLM-R-large, 24 layers, hidden 1024, vocab 250002), so it is almost
#: certainly an Arabic fine-tune *of* v2-m3 — which makes this the direct test of
#: whether that fine-tune helped or cost general reranking ability.
#:
#: jina-v2 and gte are half-depth (12 layers vs 24). If either matches Namaa it
#: wins outright on latency, which is currently 4.6s per query.
ALL_CANDIDATES = {
    "none": None,
    "bge-reranker-base": "BAAI/bge-reranker-base",
    "Mizan-Rerank-v1": "ALJIACHI/Mizan-Rerank-v1",
    "Namaa-ARA-Reranker-V1": "NAMAA-Space/Namaa-ARA-Reranker-V1",
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "jina-reranker-v2": "jinaai/jina-reranker-v2-base-multilingual",
    "gte-multilingual-reranker": "Alibaba-NLP/gte-multilingual-reranker-base",
}

#: Default round: the incumbent, the control, and the untested modern ones that
#: actually load in this environment.
#:
#: ``jina-reranker-v2`` is excluded, not skipped silently: its custom modeling
#: code imports ``create_position_ids_from_input_ids`` from
#: ``transformers.models.xlm_roberta.modeling_xlm_roberta``, a private helper
#: present when jina's code was written and removed in the installed
#: transformers (5.14.1). Confirmed a real version incompatibility, not a local
#: setup gap — bge-reranker-v2-m3 and gte-multilingual-reranker both load and
#: separate a trivial pair correctly on the same environment. Fixing it means
#: pinning an older transformers globally, which risks the rest of the working
#: pipeline for one candidate model; revisit only if a jina release catches up.
#: ``gte-multilingual-reranker`` is excluded for the same class of reason: its
#: custom code crashes with a CUDA device-side assert on realistic batches. The
#: first cause was real and fixed (its config declares ``type_vocab_size=1``, so
#: the ``token_type_ids=1`` that sequence-pair tokenization emits for the second
#: segment is an out-of-bounds embedding lookup — see ``rerank.score``). It still
#: crashes past that on longer mixed-length batches, alongside
#: ``rope_type='ntk'`` validation warnings at load, pointing at its RoPE
#: implementation under transformers 5.14.1. It scores a 2-passage toy batch
#: fine, which is exactly why the smoke test had to use realistic lengths.
DEFAULT_ROUND = [
    "none",
    "Namaa-ARA-Reranker-V1",
    "bge-reranker-v2-m3",
]

CANDIDATES = [(k, ALL_CANDIDATES[k]) for k in DEFAULT_ROUND]

CONTROL = "none"
POOL_SIZE = 30
TOP_K = 10


def hit_at(r, k: int) -> float:
    return 1.0 if r.first_hit_rank is not None and r.first_hit_rank <= k else 0.0


def rr(r) -> float:
    return 1.0 / r.first_hit_rank if r.first_hit_rank else 0.0


def _score_all(rr_model, pools, questions) -> list:
    """Re-score every cached pool with one cross-encoder.

    Separated out so the caller can wrap the whole pass in one try/except: a
    model that loads cleanly can still fail on real inputs, and the failure
    should cost that model, not the run.
    """
    import numpy as np

    from arabic_legal_rag.retrieval.retriever import RetrievedChunk

    reranked = []
    for pool, q in zip(pools, questions):
        if not pool:
            reranked.append([])
            continue
        logits = rr_model.score(q.question, [h.chunk.embed_text() for h in pool])
        out = []
        for idx in np.argsort(-logits)[:TOP_K]:
            hit = pool[idx]
            out.append(
                RetrievedChunk(
                    chunk=hit.chunk, position=hit.position,
                    score=float(logits[idx]), score_type="rerank",
                    dense_score=hit.dense_score, bm25_score=hit.bm25_score,
                    rerank_score=float(logits[idx]), arm_ranks=hit.arm_ranks,
                )
            )
        reranked.append(out)
    return reranked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", help="device for the cross-encoders")
    ap.add_argument("--embed-device", default="cpu")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--eval-set", default="eval_set_lookup_large.jsonl")
    ap.add_argument("--config", default=C.SHIPPED.name,
                    help="named pipeline config (see config.CONFIGS); "
                         "use improved_gate for the Arabic-native encoder")
    ap.add_argument("--models", nargs="*", default=None,
                    help="subset of labels from ALL_CANDIDATES; default is "
                         "the incumbent, the no-reranker control and the "
                         "untested modern cross-encoders")
    args = ap.parse_args()

    if args.models:
        unknown = [m for m in args.models if m not in ALL_CANDIDATES]
        if unknown:
            raise SystemExit(f"unknown model label(s): {unknown}; "
                             f"known: {sorted(ALL_CANDIDATES)}")
        candidates = [(m, ALL_CANDIDATES[m]) for m in args.models]
    else:
        candidates = CANDIDATES


    path = C.EVAL_DIR / args.eval_set
    if not path.exists():
        raise SystemExit(f"{path} missing — run scripts/11_build_large_slice.py")

    questions = [q for q in read_eval_set(path) if q.question_type == "retrievable"]
    if args.limit:
        questions = questions[: args.limit]
    print(f"Eval slice: {len(questions)} questions ({args.eval_set})\n")

    cfg = C.get_config(args.config)
    store = ChunkStore.load(cfg)

    # ---- retrieve once, reuse for every model -------------------------
    pool_cfg = C.RetrievalConfig(
        mode=cfg.retrieval.mode, use_reranker=False, top_k=POOL_SIZE,
        candidate_k=cfg.retrieval.candidate_k, deduplicate=True,
    )
    retriever = Retriever(store, pool_cfg, embed_device=args.embed_device)

    print(f"Building shared candidate pools (top-{POOL_SIZE}) ...")
    t0 = time.time()
    pools: list[list[RetrievedChunk]] = []
    for i, q in enumerate(questions, start=1):
        pools.append(retriever.retrieve(q.question))
        if i % 100 == 0:
            print(f"  {i}/{len(questions)}")
    print(f"  done in {time.time()-t0:.0f}s\n")

    # ---- score each model over the identical pools ---------------------
    import numpy as np

    per_model_results: dict[str, list] = {}
    timings: dict[str, float] = {}

    for label, model_id in candidates:
        print(f"[{label}]")
        if model_id is None:
            reranked = [p[:TOP_K] for p in pools]
            timings[label] = 0.0
        else:
            try:
                from arabic_legal_rag.retrieval.rerank import CrossEncoderReranker

                t0 = time.time()
                rr_model = CrossEncoderReranker(model_name=model_id, device=args.device)
                print(f"  loaded in {time.time()-t0:.1f}s "
                      f"(device={rr_model.device}, fp16={rr_model.fp16})")
            except Exception as exc:
                print(f"  SKIPPED — could not load: {str(exc)[:160]}\n")
                continue

            reranked = []
            t0 = time.time()
            try:
                reranked = _score_all(rr_model, pools, questions)
            except Exception as exc:
                # A model can load cleanly and still fail mid-scoring on real
                # inputs — gte-multilingual-reranker did exactly that, taking
                # the whole run down after Namaa had already finished. Worse,
                # a CUDA device-side assert poisons the context for the entire
                # process, so every later model would fail too. Stop here and
                # still report whatever scored successfully, rather than losing
                # completed work to a later candidate's bug.
                print(f"  FAILED during scoring: {type(exc).__name__}: "
                      f"{str(exc)[:200]}")
                print("  aborting remaining models (CUDA context may be "
                      "unusable); reporting models completed so far\n")
                break
            timings[label] = (time.time() - t0) / max(1, len(questions))
            rr_model.unload()

        results = [score_question(q, hits, k_max=TOP_K)
                   for q, hits in zip(questions, reranked)]
        per_model_results[label] = results


        r1 = sum(hit_at(r, 1) for r in results) / len(results)
        r5 = sum(hit_at(r, 5) for r in results) / len(results)
        mrr = sum(rr(r) for r in results) / len(results)
        print(f"  recall@1={r1:.3f}  recall@5={r5:.3f}  MRR@10={mrr:.3f}  "
              f"{timings[label]*1000:.0f}ms/query\n")

    if CONTROL not in per_model_results:
        raise SystemExit("control arm missing")

    # ---- report --------------------------------------------------------
    metrics = [
        ("recall@1", lambda r: hit_at(r, 1)),
        ("recall@5", lambda r: hit_at(r, 5)),
        ("recall@10", lambda r: hit_at(r, 10)),
        ("MRR@10", rr),
    ]

    slice_name = "large-lookup" if "large" in args.eval_set else "curated"
    lines = [
        f"# Reranker comparison — {slice_name} slice",
        "",
        f"Slice: **{len(questions)} questions** (`{args.eval_set}`). "
        "Every model re-scores an identical cached candidate pool, so the "
        "cross-encoder is the only variable.",
        "",
        "The `none` arm is RRF ordering with no cross-encoder. It is the bar that "
        "matters: the incumbent `bge-reranker-base` *loses* to it on the curated "
        "set, so a replacement has to beat plain fusion, not just beat the incumbent.",
        "",
        "## Results",
        "",
        "| model | recall@1 | recall@5 | MRR@10 | ms/query |",
        "|---|---|---|---|---|",
    ]
    for label in per_model_results:
        res = per_model_results[label]
        cells = [f"{sum(fn(r) for r in res)/len(res):.3f}" for _, fn in metrics]
        lines.append(
            f"| `{label}` | {cells[0]} | {cells[1]} | {cells[3]} | "
            f"{timings[label]*1000:.0f} |"
        )

    lines += [
        "",
        "## Paired bootstrap vs no-reranker control",
        "",
        "| model | metric | delta | 95% CI | p | verdict |",
        "|---|---|---|---|---|---|",
    ]
    control = per_model_results[CONTROL]
    summary: dict[str, dict] = {}
    for label, res in per_model_results.items():
        if label == CONTROL:
            continue
        summary[label] = {}
        for name, fn in metrics:
            cmp = paired_bootstrap([fn(r) for r in control], [fn(r) for r in res])
            summary[label][name] = cmp.to_dict()
            lines.append(
                f"| `{label}` | {name} | {cmp.delta*100:+.1f} pp | "
                f"[{cmp.lower*100:+.1f}, {cmp.upper*100:+.1f}] | {cmp.p_value:.3f} | "
                f"{cmp.verdict} |"
            )

    lines += ["", "## Point estimates with intervals", "",
              "| model | recall@1 |", "|---|---|"]
    for label, res in per_model_results.items():
        ci = bootstrap_ci([hit_at(r, 1) for r in res])
        lines.append(f"| `{label}` | {ci.format()} |")

    # Name outputs per slice — a single fixed filename silently overwrote the
    # large-slice report when the curated run followed it.
    out_md = C.REPORTS_DIR / f"reranker_comparison_{slice_name}.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (C.RESULTS_DIR / f"reranker_comparison_{slice_name}.json").write_text(
        json.dumps(
            {
                "eval_set": args.eval_set,
                "n_questions": len(questions),
                "pool_size": POOL_SIZE,
                "ms_per_query": {k: round(v * 1000, 1) for k, v in timings.items()},
                "point_estimates": {
                    label: {
                        name: round(sum(fn(r) for r in res) / len(res), 4)
                        for name, fn in metrics
                    }
                    for label, res in per_model_results.items()
                },
                "vs_control": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"-> {out_md}")


if __name__ == "__main__":
    main()
