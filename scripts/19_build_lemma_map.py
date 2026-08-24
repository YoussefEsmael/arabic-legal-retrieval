"""Build a surface-form -> lemma map with CAMeL Tools. RUNS IN THE `camel` ENV.

    conda activate camel
    python scripts/19_build_lemma_map.py

**Why this is a separate script in a separate environment.** CAMeL Tools pins
``numpy<2`` and ``transformers==4.43.4``; installing it into ``myenv`` would
downgrade numpy 2.2.6 -> 1.26.4 and transformers 5.14.1 -> 4.43.4, breaking
torch 2.6.0+cu124, FAISS, bge-m3 and the Namaa reranker — and with them the
42,502-chunk index. So CAMeL runs in quarantine and its output crosses the
boundary as plain JSON. The main pipeline gains lemmatization with **zero**
runtime dependency on CAMeL.

It is also simply faster: the corpus has far fewer *unique* surface forms than
tokens, so each form is analysed once here instead of on every query.

Deliberately standalone — it cannot import ``arabic_legal_rag`` because that
package lives in the other environment, so the light-normalisation below is
duplicated from ``arabic.normalize_light`` and must be kept consistent with it.
A test in the main env pins that correspondence.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks_article_640_120.jsonl"
OUT = PROJECT_ROOT / "data" / "processed" / "lemma_map.json"

# --- mirrored from arabic_legal_rag.arabic (see module docstring) ------------
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = re.compile(r"ـ+")
_WS = re.compile(r"[ \t‏‎]+")
_NON_TOKEN = re.compile(r"[^ء-غف-ي0-9a-zA-Z]+")


def normalize_light(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _TATWEEL.sub("", text)
    text = _DIACRITICS.sub("", text)
    text = text.replace("‏", "").replace("‎", "").replace("­", "")
    text = _WS.sub(" ", text)
    return text.strip()


def strip_diacritics(text: str) -> str:
    return _DIACRITICS.sub("", unicodedata.normalize("NFKC", text))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=1,
                    help="skip surface forms rarer than this")
    ap.add_argument("--limit", type=int, default=None, help="cap forms, for smoke tests")
    args = ap.parse_args()

    if not CHUNKS.exists():
        raise SystemExit(f"{CHUNKS} not found — run scripts/02_chunk.py first")

    print("collecting surface forms ...")
    counts: Counter[str] = Counter()
    with CHUNKS.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            text = normalize_light(json.loads(line)["text"])
            for tok in _NON_TOKEN.split(text):
                # Digits carry no morphology; length-1 tokens are clitic debris.
                if len(tok) > 1 and not tok.isdigit():
                    counts[tok] += 1

    forms = [f for f, n in counts.items() if n >= args.min_count]
    if args.limit:
        forms = forms[: args.limit]
    print(f"  {len(counts):,} distinct forms, {len(forms):,} above min-count "
          f"(total tokens {sum(counts.values()):,})")

    print("loading CAMeL morphology database ...")
    t0 = time.time()
    from camel_tools.morphology.analyzer import Analyzer
    from camel_tools.morphology.database import MorphologyDB

    analyzer = Analyzer(MorphologyDB.builtin_db())
    print(f"  loaded in {time.time()-t0:.1f}s")

    print(f"lemmatising {len(forms):,} forms ...")
    lemma_map: dict[str, str] = {}
    unresolved = 0
    t0 = time.time()

    for i, form in enumerate(forms, start=1):
        try:
            analyses = analyzer.analyze(form)
        except Exception:
            analyses = []
        if not analyses:
            unresolved += 1
            continue
        # The plain Analyzer returns unranked analyses, so take the lemma that
        # the largest number of them agree on. A ranked disambiguator would be
        # better but needs sentence context, which a vocabulary map has none of.
        lemmas = Counter(
            strip_diacritics(a["lex"]) for a in analyses if a.get("lex")
        )
        if not lemmas:
            unresolved += 1
            continue
        lemma = lemmas.most_common(1)[0][0]
        if lemma and lemma != form:
            lemma_map[form] = lemma
        if i % 20000 == 0:
            rate = i / (time.time() - t0)
            print(f"    {i:,}/{len(forms):,}  ({rate:.0f}/s)")

    elapsed = time.time() - t0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(lemma_map, ensure_ascii=False), encoding="utf-8"
    )

    covered = len(forms) - unresolved
    print(f"\n  analysed in {elapsed/60:.1f} min")
    print(f"  resolved: {covered:,}/{len(forms):,} ({covered/max(1,len(forms))*100:.1f}%)")
    print(f"  map entries (lemma differs from surface): {len(lemma_map):,}")
    print(f"  -> {OUT}  ({OUT.stat().st_size/1e6:.1f} MB)")

    print("\n  samples:")
    for form in list(lemma_map)[:10]:
        print(f"    {form}  ->  {lemma_map[form]}")


if __name__ == "__main__":
    main()
