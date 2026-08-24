"""Build the large auto-generated eval slice used for model-selection A/Bs.

    python scripts/11_build_large_slice.py

**Why a second eval set exists.** The curated set has 33 answerable questions and
a minimum detectable effect of ~24 pp (see `reports/significance.md`). The
difference between two competent rerankers is 3-8 pp. Comparing models on the
curated set would therefore be picking by coin flip while quoting three decimal
places.

So the project uses two tiers, and says which is which every time it reports a
number:

- **large slice (this file)** — every HF-anchored article that ships an article
  number, turned into a deterministic lookup question by template. No LLM is
  involved, so there is no generation bias and no lexical leakage beyond the law
  name and article number that the question is *supposed* to contain. Used for
  A/B decisions between interchangeable components.
- **curated slice** (`eval_set.jsonl`) — 33 hand-reviewed questions in natural
  phrasing. Used for headline claims, where question realism matters more than
  volume.

The large slice is deliberately *narrow*: it is entirely article-number lookups,
which is one query class, not a model of real traffic. That is acceptable for
its job — choosing between rerankers on the query class where the current one is
measurably weakest (lookup recall@1 = 0.375) — and unacceptable as a headline
number. It is never merged into the curated set.
"""

from __future__ import annotations

import re
import sys
from collections import Counter

import pandas as pd

from arabic_legal_rag import config as C
from arabic_legal_rag.arabic import normalize_aggressive
from arabic_legal_rag.chunking.segment import RX_ARTICLE
from arabic_legal_rag.ingest import load_corpus
from arabic_legal_rag.evaluation.dataset import (
    EvalQuestion,
    GoldRef,
    make_probes,
    write_eval_set,
)
from arabic_legal_rag.evaluation.generate import LOOKUP_TEMPLATES
from arabic_legal_rag.evaluation.seed import build_seed_bank
from arabic_legal_rag.evaluation.significance import minimum_detectable_effect

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

OUT = C.EVAL_DIR / "eval_set_lookup_large.jsonl"

#: How far before the anchored article a heading may sit and still be *its*
#: heading. Tight on purpose: the marker must immediately precede the article
#: text, which is what makes the attribution safe. Spot-checking at 40
#: characters produced a misattribution (asked about article 188, the preceding
#: marker was 185), so the window is narrowed to essentially "adjacent".
MAX_HEADING_GAP = 12


def recover_article_number(doc_text_norm: str, char_start: int) -> str | None:
    """Read the article number printed immediately before an anchored article.

    The HF instruction dataset leaves ``article_number`` blank on every
    penal-code row, which would restrict the whole slice to a single law. But
    the number is not missing from the *world* — it is printed in the corpus
    document, directly before the article text, and the corpus is also HF data.
    Reading it there keeps ground truth upstream-derived.

    The safety condition is proximity: the heading must end within
    ``MAX_HEADING_GAP`` characters of where the anchored article begins. A
    marker further away is some other article's heading, or a cross-reference,
    and is rejected rather than guessed at. Anything ambiguous is dropped — a
    question asking about the wrong article number would corrupt the slice far
    more than a smaller sample would.
    """
    window_start = max(0, char_start - 300)
    window = doc_text_norm[window_start:char_start]

    best: str | None = None
    for m in RX_ARTICLE.finditer(window):
        if m.group("def"):
            continue  # definite form is a cross-reference, not a heading
        gap = len(window) - m.end()
        if gap <= MAX_HEADING_GAP:
            num = m.group("num")
            if num.isdigit():
                best = num
    return best


def enrich_missing_article_numbers(seeds: list, corpus: pd.DataFrame) -> int:
    """Fill blank article numbers from the corpus text. Returns count recovered."""
    by_doc = {row.doc_id: row.text for row in corpus.itertuples()}
    normalized: dict[str, str] = {}
    recovered = 0

    for seed in seeds:
        if seed.article_no.isdigit() or not seed.doc_id or seed.char_start is None:
            continue
        if seed.doc_id not in normalized:
            normalized[seed.doc_id] = normalize_aggressive(by_doc.get(seed.doc_id, ""))
        num = recover_article_number(normalized[seed.doc_id], seed.char_start)
        if num:
            seed.article_no = num
            recovered += 1
    return recovered


#: Verification regex — accepts the bracketed forms "ماده [461]" and "ماده (461)"
#: that appear throughout this corpus, as well as the bare form.
_VERIFY_MARKER = re.compile(r"(?<![ا-ي])ماده?\s*[\(\[]?\s*([0-9]+)")


def self_check(questions: list[EvalQuestion], corpus: pd.DataFrame,
               sample_size: int = 60, seed: int = 0) -> tuple[int, int]:
    """Confirm each question's article number matches the heading in the corpus.

    Recovered numbers are inferred, so the slice verifies itself rather than
    asking to be trusted: for a random sample, locate the gold probe in the
    source document and check that the nearest preceding article heading carries
    the number the question asks about. Returns ``(matched, mismatched)``.
    """
    import random

    by_doc = {r.doc_id: normalize_aggressive(r.text) for r in corpus.itertuples()}
    rng = random.Random(seed)
    sample = rng.sample(questions, min(sample_size, len(questions)))

    matched = mismatched = 0
    for q in sample:
        gold = q.gold[0]
        doc = by_doc.get(gold.doc_id, "")
        probe = gold.probes[0] if gold.probes else ""
        pos = doc.find(probe) if probe else -1
        if pos == -1:
            continue
        markers = list(_VERIFY_MARKER.finditer(doc[max(0, pos - 60):pos]))
        if not markers:
            continue
        if markers[-1].group(1) == gold.article_no:
            matched += 1
        else:
            mismatched += 1
    return matched, mismatched


def main() -> None:
    seeds = [s for s in build_seed_bank() if s.anchored]
    before = sum(1 for s in seeds if s.article_no.isdigit())
    recovered = enrich_missing_article_numbers(seeds, load_corpus())
    print(f"article numbers: {before} from HF metadata, "
          f"{recovered} recovered from corpus text")

    numbered = [s for s in seeds if s.article_no.isdigit()]

    # Deduplicate by (law, article). The HF dataset sometimes ships one article
    # across several rows, and two questions asking about the same provision are
    # not two independent observations — keeping both would inflate n and make
    # the bootstrap intervals narrower than the evidence justifies.
    seen: set[tuple[str, str]] = set()
    unique: list = []
    for seed in numbered:
        key = (seed.law_title, seed.article_no)
        if key in seen:
            continue
        seen.add(key)
        unique.append(seed)
    duplicates = len(numbered) - len(unique)
    print(f"dropped {duplicates} duplicate (law, article) pairs")
    numbered = unique

    questions: list[EvalQuestion] = []
    for i, seed in enumerate(numbered):
        # Rotate templates so the set is not one fixed surface form. This does
        # not create independent samples — it varies phrasing, nothing more.
        template = LOOKUP_TEMPLATES[i % len(LOOKUP_TEMPLATES)]
        questions.append(
            EvalQuestion(
                qid=f"lk_{i:04d}",
                question=template.format(
                    article_no=seed.article_no, law_title=seed.law_title
                ),
                question_type="retrievable",
                gold=[
                    GoldRef(
                        doc_id=seed.doc_id or "",
                        law_title=seed.law_title,
                        article_no=seed.article_no,
                        probes=make_probes(seed.article_text),
                        seed_id=seed.seed_id,
                    )
                ],
                answer_gist=seed.article_text[:280].strip(),
                legal_domain=seed.legal_domain,
                notes="large-slice lookup; template-generated, no LLM involved",
            )
        )

    write_eval_set(questions, OUT)

    n = len(questions)
    mde = minimum_detectable_effect(n)
    curated_mde = minimum_detectable_effect(33)
    by_law = Counter(q.gold[0].law_title[:40] for q in questions)

    print(f"wrote {n} lookup questions -> {OUT}")
    for law, count in by_law.most_common():
        print(f"    {count:>4}  {law}")
    print()
    print(f"  minimum detectable effect: ~{mde*100:.1f} pp  "
          f"(curated slice: ~{curated_mde*100:.1f} pp)")
    print(f"  → {curated_mde/mde:.1f}x more sensitive for A/B model comparisons")

    matched, mismatched = self_check(questions, load_corpus())
    total = matched + mismatched
    if total:
        print(f"\n  self-check: {matched}/{total} sampled questions have their article "
              f"number confirmed against the corpus heading "
              f"({matched/total*100:.1f}% precision)")
        if mismatched:
            print(f"  ⚠ {mismatched} misattributed — tighten MAX_HEADING_GAP")

    if n < 150:
        print("\n  ⚠ fewer questions than expected — check the seed bank anchored")


if __name__ == "__main__":
    main()
