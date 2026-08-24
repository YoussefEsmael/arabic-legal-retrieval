"""Day 1: download the corpus, snapshot it locally, and profile it by hand.

    python scripts/01_ingest.py [--force] [--show-markers]

Writes reports/data_profile.{md,json}. Read the markdown output before touching
the chunker — the marker-coverage table is what the article chunker is built on.
"""

from __future__ import annotations

import argparse

from arabic_legal_rag import config as C
from arabic_legal_rag.ingest import (
    ARTICLE_MARKER_PATTERNS,
    load_corpus,
    load_instructions,
    profile_corpus,
    sample_marker_contexts,
    write_profile_report,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download, ignore parquet cache")
    ap.add_argument("--show-markers", action="store_true", help="print raw marker contexts")
    args = ap.parse_args()

    print(f"Loading {C.CORPUS_DATASET} ...")
    df = load_corpus(force=args.force)
    print(f"  {len(df):,} documents -> {C.CORPUS_PARQUET}")

    print(f"Loading {C.INSTRUCT_DATASET} ...")
    instr = load_instructions(force=args.force)
    print(f"  {len(instr):,} instruction examples -> {C.INSTRUCT_PARQUET}")

    print("Profiling corpus ...")
    profile = profile_corpus(df)
    path = write_profile_report(profile)

    ts = profile.token_stats
    print(f"\n  docs={profile.n_docs:,}  tokens={profile.n_tokens:,}")
    print(f"  tokens/doc: median={ts['median']:,.0f} mean={ts['mean']:,.0f} max={ts['max']:,}")
    print(f"  distinct law_name={profile.law_names:,}  duplicate texts={profile.duplicate_texts}")
    print("\n  marker coverage (% of docs / total hits):")
    for name in profile.marker_doc_coverage:
        print(
            f"    {name:<14} {profile.marker_doc_coverage[name]*100:6.1f}%  "
            f"{profile.marker_total_hits[name]:>8,}"
        )
    print(f"\n  report -> {path}")

    if args.show_markers:
        for name, pattern in ARTICLE_MARKER_PATTERNS.items():
            print(f"\n--- {name} ---")
            for snippet in sample_marker_contexts(df, pattern, n=5):
                print(f"    {snippet[:160]}")


if __name__ == "__main__":
    main()
