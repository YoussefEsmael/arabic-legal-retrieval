"""Apply index hygiene: drop foreign-jurisdiction chunks, clean scraping debris.

    python scripts/17_clean_index.py --dry-run     # report only, change nothing
    python scripts/17_clean_index.py               # apply, rebuild indexes

**Why this is cheap.** A naive implementation would re-embed all 42,584 chunks
(~1 hour on this GPU). Instead, the existing embedding matrix is reused
row-wise: removed chunks have their rows dropped, and only chunks whose *text
actually changed* are re-embedded — roughly 130 of them, a few seconds. The
FAISS index is rebuilt from the resulting matrix and BM25 from the cleaned text
(~25s).

The original chunk file and index are backed up before anything is overwritten,
since this is the first operation in the project that destroys data rather than
adding to it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys

import numpy as np

from arabic_legal_rag import config as C
from arabic_legal_rag.chunking.base import read_chunks, write_chunks
from arabic_legal_rag.hygiene import apply_hygiene
from arabic_legal_rag.indexing.dense import build_dense
from arabic_legal_rag.indexing.sparse import build_bm25

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    ap.add_argument("--device", default="cuda", help="device for re-embedding changed chunks")
    ap.add_argument("--strategy", default="article", choices=["article", "fixed"])
    ap.add_argument("--embed-model", default=None,
                    help="encoder whose index to operate on; `gate` for "
                         "GATE-AraBert-v1. Must match the index being "
                         "maintained, or the wrong directory is rebuilt.")
    ap.add_argument("--contextual", action="store_true",
                    help="operate on the genre/subject-enriched index")
    args = ap.parse_args()

    embed_model = {None: C.EMBED_MODEL, "gate": C.EMBED_MODEL_GATE}.get(
        args.embed_model, args.embed_model
    )
    cfg = C.PipelineConfig(
        name="hygiene",
        chunk=C.ChunkConfig(strategy=args.strategy,
                            contextual_header=args.contextual),
        embed_model=embed_model,
    )
    print(f"index: {cfg.index_dir.name}")
    chunks_path = cfg.chunks_path
    index_dir = cfg.index_dir
    vectors_path = index_dir / "dense_vectors.npy"

    chunks = read_chunks(chunks_path)
    print(f"loaded {len(chunks):,} chunks from {chunks_path.name}")

    original_texts = [c.text for c in chunks]
    kept, kept_indices, report = apply_hygiene(chunks)

    print(f"\n  foreign-jurisdiction chunks removed: {report.n_foreign_removed}")
    for law, n in report.foreign_laws.items():
        print(f"      {n:>3}  {law[:70]}")
    print(f"  chunks cleaned of navigation debris:  {report.n_debris_cleaned}")
    print(f"  chunks that were pure debris (dropped): {report.n_emptied_removed}")
    print(f"  characters removed: {report.total_chars_removed:,}")
    print(f"\n  {report.n_chunks_before:,} -> {report.n_chunks_after:,} chunks")

    if args.dry_run:
        print("\n[dry run] nothing written")
        return

    if not vectors_path.exists():
        raise SystemExit(f"{vectors_path} missing — cannot reuse embeddings")
    vectors = np.load(vectors_path)
    if vectors.shape[0] != report.n_chunks_before:
        raise SystemExit(
            f"vector/chunk mismatch: {vectors.shape[0]} vectors vs "
            f"{report.n_chunks_before} chunks — index is stale, rebuild with 03_index.py"
        )

    # Back up before destroying anything.
    backup_dir = C.PROJECT_ROOT / "backup_pre_hygiene"
    backup_dir.mkdir(exist_ok=True)
    shutil.copy2(chunks_path, backup_dir / chunks_path.name)
    shutil.copy2(vectors_path, backup_dir / f"{cfg.chunk.slug()}_dense_vectors.npy")
    print(f"\n  backed up originals -> {backup_dir}")

    # Reuse embeddings for surviving chunks; re-embed only changed text.
    kept_vectors = vectors[kept_indices]
    changed = [
        i for i, (chunk, src) in enumerate(zip(kept, kept_indices))
        if chunk.text != original_texts[src]
    ]
    print(f"  reusing {len(kept_vectors) - len(changed):,} existing embeddings")
    print(f"  re-embedding {len(changed)} changed chunks ...")

    if changed:
        from arabic_legal_rag.embeddings import Embedder

        embedder = Embedder(model_name=cfg.embed_model, device=args.device)
        new_vecs = embedder.encode(
            [kept[i].embed_text(contextual=args.contextual) for i in changed], show_progress=False
        )
        kept_vectors[changed] = new_vecs
        embedder.unload()

    write_chunks(kept, chunks_path)
    np.save(vectors_path, kept_vectors)

    chunk_ids = [c.chunk_id for c in kept]
    print("  rebuilding FAISS ...")
    build_dense(kept_vectors, chunk_ids, cfg.embed_model).save(index_dir)
    print("  rebuilding BM25 ...")
    bm25 = build_bm25([c.embed_text(contextual=args.contextual) for c in kept], chunk_ids)
    bm25.save(index_dir)

    meta_path = index_dir / "store_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update({
        "n_chunks": len(kept),
        "vocab_size": len(bm25.vocab),
        "hygiene_applied": report.to_dict(),
    })
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    (C.RESULTS_DIR / "hygiene_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n  index rebuilt: {len(kept):,} chunks, vocab {len(bm25.vocab):,}")
    print(f"  -> {C.RESULTS_DIR / 'hygiene_report.json'}")


if __name__ == "__main__":
    main()
