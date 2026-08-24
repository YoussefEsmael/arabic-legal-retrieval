"""Re-point eval gold at the edition of the law actually in force.

    python scripts/23_repoint_gold_editions.py
    python scripts/23_repoint_gold_editions.py --dry-run

Writes ``data/eval/eval_set_current.jsonl`` — never edits the original in place.

## Why

``eval_set_full.jsonl`` was built without an edition policy. Where a statute
exists in the corpus as several amended editions, gold was assigned to whichever
document the question author happened to anchor on. Measured on the one family
carrying explicit amendment evidence (``قانون المرافعات``), 8 of 16 gold labels
point at the **superseded** text.

The consequence is not academic. It inverts what the metric rewards:

  * ``dq_170`` — gold is the amended edition. Retrieval returning the current
    text scores a hit. Correct.
  * ``dq_041`` — gold is the superseded edition. Retrieval returning the
    *current* text scores a **miss**, and adding the edition-currency prior
    pushed it from rank 1 to rank 4.

So the eval actively penalises citing law in force. Optimising against it means
getting better at citing repealed statutes, which for a legal assistant is the
wrong direction.

## What this does, and does not, change

Only the *edition* a gold reference points at, and only where the corpus states
which edition governs — a ``ranked`` family in ``editions.json``, meaning some
member carries `طبقا لأحدث التعديلات` or `المعدل بالقانون رقم N لسنة YYYY`.
Co-equal families (the Civil Code's copies, with no version marker on any of
them) are left alone: there is no evidence to move them toward.

Questions, answer gists, domains and qids are untouched, so the two sets stay
paired question-for-question and results remain directly comparable.

Probes are regenerated from the *current* edition's text, because probes are
literal substrings — reusing the superseded edition's probes against the amended
article would fail to match wherever the amendment changed the wording, which is
exactly the case this exists to fix.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from arabic_legal_rag import config as C
from arabic_legal_rag.chunking.base import read_chunks
from arabic_legal_rag.editions import EditionRegistry
from arabic_legal_rag.evaluation.dataset import (
    article_keys,
    gold_article_key,
    make_probes,
)

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", default="eval_set_full.jsonl")
    ap.add_argument("--out", default="eval_set_current.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    reg = EditionRegistry.load(C.PROCESSED_DIR / "editions.json")
    if not reg.families:
        raise SystemExit("no editions.json — run scripts/21_detect_editions.py")

    # doc_id -> article key -> chunk text, for probe regeneration.
    by_doc: dict[str, dict[str, str]] = {}
    for c in read_chunks(C.SHIPPED.chunks_path):
        if c.segment_kind != "article" or not c.article_label:
            continue
        d = by_doc.setdefault(c.doc_id, {})
        for key in article_keys(c.article_label):
            d.setdefault(key, c.text)

    src = C.EVAL_DIR / args.eval_set
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines()]

    moved, skipped_no_article, untouched = [], [], 0

    for row in rows:
        for gold in row.get("gold", []):
            doc_id = gold["doc_id"]
            fam = reg.family_of(doc_id)
            if fam is None or not fam.ranked or fam.is_current(doc_id):
                untouched += 1
                continue

            art = gold_article_key(gold.get("article_no"))
            # Prefer a current-edition document that actually carries this
            # article; a family can hold several current copies.
            target = next(
                (d for d in fam.current_doc_ids if art and art in by_doc.get(d, {})),
                None,
            )
            if target is None:
                # The amendment may have repealed or renumbered the article.
                # Leaving gold where it is beats inventing a target.
                skipped_no_article.append((row["qid"], doc_id, art))
                untouched += 1
                continue

            text = by_doc[target][art]
            moved.append((row["qid"], doc_id, target, art))
            gold["doc_id"] = target
            gold["probes"] = make_probes(text)

    print(f"source: {src.name}  ({len(rows)} questions)")
    print(f"  gold refs re-pointed to the edition in force: {len(moved)}")
    print(f"  left as-is (current already, or co-equal family): {untouched}")
    if skipped_no_article:
        print(f"  skipped — article absent from the current edition: "
              f"{len(skipped_no_article)}")
        for qid, doc, art in skipped_no_article[:10]:
            print(f"      {qid}: {doc} article {art}")
    print()
    for qid, old, new, art in moved[:20]:
        print(f"   {qid:<8} article {art:<5} {old} -> {new}")

    if args.dry_run:
        print("\n(dry run — nothing written)")
        return

    out = C.EVAL_DIR / args.out
    out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(f"\n-> {out}")
    print("Both sets are paired question-for-question; report them side by side "
          "rather than replacing the original.")


if __name__ == "__main__":
    main()
