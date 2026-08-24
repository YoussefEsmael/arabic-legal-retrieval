"""Build the domain-diverse eval slice — the fallback after two rejected datasets.

    python scripts/14_build_domain_evalset.py --draft --n 180
    python scripts/14_build_domain_evalset.py --promote

Three external candidates were checked and rejected before this was written:
``kamalamarouche/Arabic_law_V0`` (Moroccan, wrong jurisdiction),
``TawasulAI/egyptian-law-articles`` (right domain, but only 1/98 sampled articles
anchor into our corpus — different edition or extraction, and its text carries
PDF-extraction corruption), and a Saudi Board-of-Grievances case dataset (wrong
jurisdiction, rulings not statutes). See ``reports/dataset_search.md``.

With no independent dataset available, ground truth is sourced directly from the
corpus via ``evaluation/domain_seed.py`` — see that module's docstring for why
gold spans are extracted independently of the production chunker rather than
reusing ``chunking/segment.py``'s packing/splitting logic.

Two-stage, same discipline as ``04_build_evalset.py``: draft with leakage
filtering, then promote only the accepted, human-reviewable candidates.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

from arabic_legal_rag import config as C
from arabic_legal_rag.evaluation.dataset import EvalQuestion, read_eval_set, write_eval_set
from arabic_legal_rag.evaluation.domain_seed import DomainSeed, build_domain_seeds
from arabic_legal_rag.evaluation.generate import (
    CandidateQuestion,
    build_lookup_question,
    candidate_to_question,
    draft_natural_question,
    write_candidates,
)
from arabic_legal_rag.evaluation.seed import SeedArticle
from arabic_legal_rag.llm import get_llm

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

CANDIDATES_PATH = C.EVAL_DIR / "candidates_domains.jsonl"
DOMAIN_SEEDS_PATH = C.EVAL_DIR / "domain_seed_bank.jsonl"
DOMAIN_EVAL_PATH = C.EVAL_DIR / "eval_set_domains.jsonl"
CRIMINAL_EVAL_PATH = C.EVAL_DIR / "eval_set.jsonl"
FULL_EVAL_PATH = C.EVAL_DIR / "eval_set_full.jsonl"


def to_seed_article(d: DomainSeed) -> SeedArticle:
    """Adapt a corpus-derived ``DomainSeed`` to the ``SeedArticle`` shape that
    ``generate.py``'s drafting functions expect, so the same prompt, the same
    leakage filter and the same lookup templates apply to both slices."""
    return SeedArticle(
        seed_id=d.seed_id,
        law_title=d.law_title,
        article_no=d.article_no,
        legal_domain=d.domain,
        article_text=d.article_text,
        doc_id=d.doc_id,
        corpus_law_name=d.law_title,
        char_start=d.char_start,
        char_end=d.char_end,
    )


def pick_seeds(seeds: list[DomainSeed], n: int, seed: int = 42) -> list[DomainSeed]:
    """Balance across domains and laws so the slice is not dominated by
    whichever domain happens to have the most raw candidates (civil: 1,583 vs
    commercial: 79)."""
    by_domain: dict[str, list[DomainSeed]] = {}
    for s in seeds:
        by_domain.setdefault(s.domain, []).append(s)

    rng = random.Random(seed)
    per_domain = max(1, n // len(by_domain))
    picked: list[DomainSeed] = []

    for domain, group in sorted(by_domain.items()):
        by_law: dict[str, list[DomainSeed]] = {}
        for s in group:
            by_law.setdefault(s.law_title, []).append(s)
        take = min(per_domain, len(group))
        per_law = max(1, take // max(1, len(by_law)))
        domain_picked: list[DomainSeed] = []
        for law, law_group in sorted(by_law.items()):
            def sort_key(s: DomainSeed) -> int:
                head = s.article_no.split()[0] if s.article_no else ""
                return int(head) if head.isdigit() else 9999

            law_group.sort(key=sort_key)
            law_take = min(per_law, len(law_group))
            step = len(law_group) / law_take
            domain_picked.extend(law_group[int(i * step)] for i in range(law_take))
        picked.extend(domain_picked[:take])

    remaining = [s for s in seeds if s not in picked]
    rng.shuffle(remaining)
    picked.extend(remaining[: max(0, n - len(picked))])
    return picked[:n]


def draft(n: int, lookup_share: float, force: bool) -> None:
    if DOMAIN_SEEDS_PATH.exists() and not force:
        seeds = [DomainSeed(**json.loads(l)) for l in
                DOMAIN_SEEDS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"reusing cached domain seed bank: {len(seeds)} spans")
    else:
        print("Scanning corpus for non-criminal-law, Egyptian, article-structured documents ...")
        seeds = build_domain_seeds()
        DOMAIN_SEEDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with DOMAIN_SEEDS_PATH.open("w", encoding="utf-8") as fh:
            for s in seeds:
                fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")

    by_domain = Counter(s.domain for s in seeds)
    print(f"  {len(seeds):,} candidate spans across {len(by_domain)} domains, "
          f"{len({s.law_title for s in seeds})} laws")
    for d, c in by_domain.most_common():
        print(f"    {c:>5}  {d}")

    chosen = pick_seeds(seeds, n)
    chosen_by_domain = Counter(s.domain for s in chosen)
    print(f"\nselected {len(chosen)} seeds for drafting:")
    for d, c in chosen_by_domain.most_common():
        print(f"    {c:>4}  {d}")

    n_lookup = int(len(chosen) * lookup_share)
    lookup_ids = {s.seed_id for s in chosen[:n_lookup]}
    print(f"\ndrafting {len(chosen)-n_lookup} natural + {n_lookup} lookup questions ...")

    llm = get_llm()
    if not llm.is_available():
        raise SystemExit(f"model {llm.model} not available in Ollama — run: ollama pull {llm.model}")

    candidates: list[CandidateQuestion] = []
    for i, dseed in enumerate(chosen, start=1):
        seed_article = to_seed_article(dseed)
        if dseed.seed_id in lookup_ids:
            cand = build_lookup_question(seed_article, template_idx=i)
        else:
            try:
                cand = draft_natural_question(llm, seed_article)
            except Exception as exc:
                print(f"  [{i}] draft failed for {dseed.seed_id}: {exc}")
                continue
        candidates.append(cand)
        flag = "ok " if cand.accepted else "REJ"
        if i % 5 == 0 or not cand.accepted:
            print(f"  [{i:>3}/{len(chosen)}] {flag} {cand.style:<8} {cand.question[:65]}")
            if not cand.accepted:
                print(f"        reason: {cand.reject_reason}")

    write_candidates(candidates, CANDIDATES_PATH)
    accepted = [c for c in candidates if c.accepted]
    print(f"\n{len(accepted)}/{len(candidates)} accepted -> {CANDIDATES_PATH}")

    leaks = sorted(c.leakage["token_overlap"] for c in accepted)
    if leaks:
        print(f"lexical overlap with source: median={leaks[len(leaks)//2]:.2f} max={leaks[-1]:.2f}")


def promote() -> None:
    if not CANDIDATES_PATH.exists():
        raise SystemExit(f"{CANDIDATES_PATH} missing — run with --draft first")
    if not DOMAIN_SEEDS_PATH.exists():
        raise SystemExit(f"{DOMAIN_SEEDS_PATH} missing — run with --draft first")

    seeds_by_id = {
        json.loads(l)["seed_id"]: DomainSeed(**json.loads(l))
        for l in DOMAIN_SEEDS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()
    }

    questions: list[EvalQuestion] = []
    with CANDIDATES_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            data = json.loads(line)
            if not data.get("accepted"):
                continue
            dseed = seeds_by_id.get(data["seed_id"])
            if dseed is None:
                continue
            cand = CandidateQuestion(**data)
            seed_article = to_seed_article(dseed)
            q = candidate_to_question(cand, seed_article, qid=f"dq_{len(questions)+1:03d}")
            q.notes = (
                f"domain-corpus-anchored (independent of production chunker); "
                f"domain={dseed.domain}; {q.notes}"
            )
            questions.append(q)

    write_eval_set(questions, DOMAIN_EVAL_PATH)
    by_domain = Counter(q.legal_domain for q in questions)
    print(f"wrote {len(questions)} domain questions -> {DOMAIN_EVAL_PATH}")
    for d, c in by_domain.most_common():
        print(f"  {d:<18} {c}")

    # Assemble the combined headline set: original criminal-law slice + new
    # domain slice. The original file is left untouched so every existing
    # report and script stays reproducible against it.
    criminal = read_eval_set(CRIMINAL_EVAL_PATH) if CRIMINAL_EVAL_PATH.exists() else []
    combined = criminal + questions
    write_eval_set(combined, FULL_EVAL_PATH)
    kinds = Counter(q.question_type for q in combined)
    print(f"\ncombined slice -> {FULL_EVAL_PATH} ({len(combined)} questions)")
    for k, c in kinds.most_common():
        print(f"  {k:<14} {c}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--n", type=int, default=180, help="seeds to draft (buffer for rejections)")
    ap.add_argument("--lookup-share", type=float, default=0.2)
    ap.add_argument("--force", action="store_true", help="rescan corpus, ignore cached seed bank")
    args = ap.parse_args()

    if not (args.draft or args.promote):
        ap.error("pass --draft and/or --promote")
    if args.draft:
        draft(args.n, args.lookup_share, args.force)
    if args.promote:
        promote()


if __name__ == "__main__":
    main()
