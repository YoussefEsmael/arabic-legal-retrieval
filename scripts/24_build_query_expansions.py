"""Pre-generate HyDE passages and paraphrases for the eval set.

    python scripts/24_build_query_expansions.py
    python scripts/24_build_query_expansions.py --kinds hyde --limit 5 --show

Writes ``data/processed/query_expansions.json``.

Generation is separated from evaluation on purpose. On a 6GB card Ollama and the
cross-encoder cannot both be resident, so doing this inline would either thrash
VRAM or serialise 197 LLM calls into the middle of a retrieval run. Pre-building
also makes the eval reproducible: the same expansions are reused across every
configuration, so a HyDE-vs-multiquery comparison is not confounded by two
different samples from a non-deterministic generator.
"""

from __future__ import annotations

import argparse
import sys
import time

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.dataset import read_eval_set
from arabic_legal_rag.llm import get_llm
from arabic_legal_rag.retrieval.query_expansion import (
    DEFAULT_N_PARAPHRASES,
    ExpansionCache,
    hyde_passage,
    paraphrases,
)

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", default="eval_set_current.jsonl")
    ap.add_argument("--kinds", nargs="*", default=["hyde", "multiquery"])
    ap.add_argument("--n", type=int, default=DEFAULT_N_PARAPHRASES)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=None, help="override the generation model")
    ap.add_argument("--show", action="store_true", help="print what was generated")
    args = ap.parse_args()

    questions = read_eval_set(C.EVAL_DIR / args.eval_set)
    # Out-of-scope questions are expanded too: the guardrail is calibrated on the
    # scores they retrieve, so skipping them would silently change what the gate
    # is measured against under these configurations.
    questions = [q for q in questions if q.question_type != "no_retrieval"]
    if args.limit:
        questions = questions[: args.limit]

    llm = get_llm(args.model)
    cache = ExpansionCache()
    print(f"model: {llm.model}   questions: {len(questions)}   "
          f"cache: {len(cache)} entries")

    t0 = time.time()
    made = {k: 0 for k in args.kinds}
    hit = {k: 0 for k in args.kinds}

    for i, q in enumerate(questions, start=1):
        for kind in args.kinds:
            n = 1 if kind == "hyde" else args.n
            cached = cache.get(kind, llm.model, q.question, n)
            if cached:
                hit[kind] += 1
                out = cached
            elif kind == "hyde":
                out = [hyde_passage(q.question, llm, cache)]
                made[kind] += 1
            else:
                out = paraphrases(q.question, llm, cache, n)
                made[kind] += 1

            if args.show:
                print(f"\n[{q.qid}] {kind}\n  Q: {q.question[:90]}")
                for v in out:
                    print(f"  > {v[:150]}")

        if i % 20 == 0:
            cache.save()  # checkpoint: a 20-minute run should survive a crash
            done = sum(made.values())
            rate = (time.time() - t0) / max(1, done) if done else 0.0
            print(f"  {i}/{len(questions)}  ({rate:.1f}s per generation)")

    cache.save()
    print(f"\ndone in {time.time()-t0:.0f}s")
    for kind in args.kinds:
        print(f"  {kind:<12} generated {made[kind]:>4}   reused {hit[kind]:>4}")
    print(f"-> {cache.path}  ({len(cache)} entries)")


if __name__ == "__main__":
    main()
