"""Day 3: build the eval set.

    python scripts/04_build_evalset.py --draft --n 34     # LLM drafts candidates
    python scripts/04_build_evalset.py --promote          # candidates -> eval set

Two deliberate stages. Drafting writes ``data/eval/candidates.jsonl`` with a
leakage score and an accept/reject flag per candidate; promotion assembles the
accepted ones plus the hand-written guardrail/routing questions into
``data/eval/eval_set.jsonl``. The split exists so the candidate file can be read
and edited by a human between the two — an eval set nobody looked at is not an
eval set.

Ground truth never comes from this project's own output: every gold reference is
an article from ``fr3on/eg-legal-instruction-following`` located inside
``dataflare/egypt-legal-corpus``. See ``evaluation/seed.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.dataset import (
    EvalQuestion,
    read_eval_set,
    write_eval_set,
)
from arabic_legal_rag.evaluation.generate import (
    CandidateQuestion,
    build_lookup_question,
    candidate_to_question,
    draft_natural_question,
    write_candidates,
)
from arabic_legal_rag.evaluation.seed import build_seed_bank
from arabic_legal_rag.llm import get_llm

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

CANDIDATES_PATH = C.EVAL_DIR / "candidates.jsonl"
MANUAL_PATH = C.EVAL_DIR / "manual_questions.jsonl"
EVAL_SET_PATH = C.EVAL_DIR / "eval_set.jsonl"


def pick_seeds(seeds, n, seed=13):
    """Sample anchored seeds, balanced across laws and spread across articles.

    Balancing by law matters: the seed pool is roughly split between criminal
    procedure and the penal code, and an unbalanced sample would make the eval
    a test of one statute while claiming to cover Egyptian criminal law.
    """
    anchored = [s for s in seeds if s.anchored and len(s.article_text) >= 250]
    by_law: dict[str, list] = {}
    for s in anchored:
        by_law.setdefault(s.law_title, []).append(s)

    rng = random.Random(seed)
    picked: list = []
    per_law = max(1, n // max(1, len(by_law)))

    for law, group in sorted(by_law.items()):
        # Spread within a law so the sample is not all of chapter one.
        group.sort(key=lambda s: int(s.article_no) if s.article_no.isdigit() else 9999)
        take = min(per_law, len(group))
        step = len(group) / take
        picked.extend(group[int(i * step)] for i in range(take))

    # Top up to n if integer division left a shortfall.
    remaining = [s for s in anchored if s not in picked]
    rng.shuffle(remaining)
    picked.extend(remaining[: max(0, n - len(picked))])
    return picked[:n]


def draft(n: int, lookup_share: float) -> None:
    print("Building seed bank from Hugging Face data ...")
    seeds = build_seed_bank()
    anchored = [s for s in seeds if s.anchored]
    print(f"  {len(seeds):,} seed articles, {len(anchored):,} anchored in corpus "
          f"({len(anchored)/max(1,len(seeds))*100:.1f}%)")

    chosen = pick_seeds(seeds, n)
    by_law = Counter(s.law_title for s in chosen)
    for law, count in by_law.most_common():
        print(f"    {count:>3} from {law[:60]}")

    # Lookup questions need an article number to ask about; only some HF rows
    # carry one, so cap the lookup quota by what is actually available.
    numbered = [s for s in chosen if s.article_no.isdigit()]
    n_lookup = min(int(len(chosen) * lookup_share), len(numbered))
    lookup_ids = {s.seed_id for s in numbered[:n_lookup]}
    print(f"  drafting {len(chosen)-n_lookup} natural + {n_lookup} lookup questions")

    llm = get_llm()
    if not llm.is_available():
        raise SystemExit(f"model {llm.model} not available in Ollama — run: ollama pull {llm.model}")

    candidates: list[CandidateQuestion] = []
    for i, seed in enumerate(chosen, start=1):
        if seed.seed_id in lookup_ids:
            cand = build_lookup_question(seed, template_idx=i)
        else:
            try:
                cand = draft_natural_question(llm, seed)
            except Exception as exc:
                print(f"  [{i}] draft failed for {seed.seed_id}: {exc}")
                continue
        candidates.append(cand)
        flag = "ok " if cand.accepted else "REJ"
        print(f"  [{i:>3}/{len(chosen)}] {flag} {cand.style:<8} {cand.question[:70]}")
        if not cand.accepted:
            print(f"        reason: {cand.reject_reason}")

    write_candidates(candidates, CANDIDATES_PATH)
    accepted = [c for c in candidates if c.accepted]
    print(f"\n  {len(accepted)}/{len(candidates)} accepted -> {CANDIDATES_PATH}")

    leaks = [c.leakage["token_overlap"] for c in accepted]
    if leaks:
        leaks.sort()
        print(f"  lexical overlap with source article: median={leaks[len(leaks)//2]:.2f} "
              f"max={leaks[-1]:.2f}")


def promote() -> None:
    if not CANDIDATES_PATH.exists():
        raise SystemExit(f"{CANDIDATES_PATH} missing — run with --draft first")

    seeds = {s.seed_id: s for s in build_seed_bank()}
    questions: list[EvalQuestion] = []

    with CANDIDATES_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            data = json.loads(line)
            if not data.get("accepted"):
                continue
            seed = seeds.get(data["seed_id"])
            if seed is None or not seed.anchored:
                continue
            cand = CandidateQuestion(**data)
            questions.append(
                candidate_to_question(cand, seed, qid=f"q_{len(questions)+1:03d}")
            )

    manual = read_eval_set(MANUAL_PATH) if MANUAL_PATH.exists() else []
    questions.extend(manual)

    write_eval_set(questions, EVAL_SET_PATH)
    kinds = Counter(q.question_type for q in questions)
    print(f"wrote {len(questions)} questions -> {EVAL_SET_PATH}")
    for kind, count in kinds.most_common():
        print(f"  {kind:<14} {count}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--n", type=int, default=34, help="candidates to draft")
    ap.add_argument("--lookup-share", type=float, default=0.25,
                    help="fraction that are article-number lookups (exercise BM25)")
    args = ap.parse_args()

    if not (args.draft or args.promote):
        ap.error("pass --draft and/or --promote")
    if args.draft:
        draft(args.n, args.lookup_share)
    if args.promote:
        promote()


if __name__ == "__main__":
    main()
