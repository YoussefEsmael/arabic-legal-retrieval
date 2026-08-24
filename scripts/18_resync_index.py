"""Rebuild the index from the current chunk file, reusing whatever embeddings still apply.

    python scripts/18_resync_index.py --device cuda

Chunk *metadata* changes (sub-law provenance, hygiene) alter what gets embedded
without altering most chunk text, so a full re-embed is almost always waste. A
chunk's embedding is still valid whenever its ``embed_text()`` — the citation
header plus the body — is byte-identical to what was embedded before.

This script diffs the current chunk file against a reference snapshot by
``chunk_id``, reuses every matching vector, and re-embeds only the remainder.
Applies hygiene on the way through, since re-chunking from the raw corpus
reintroduces the foreign-jurisdiction and scraped-debris content that
``17_clean_index.py`` removes.
"""

from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--strategy", default="article", choices=["article", "fixed"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--reference-chunks",
        default="backup_pre_hygiene/chunks_article_640_120.jsonl",
        help="snapshot the cached vectors were built from",
    )
    ap.add_argument(
        "--reference-vectors",
        default="backup_pre_hygiene/article_640_120_dense_vectors.npy",
    )
    ap.add_argument("--skip-hygiene", action="store_true")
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
        name="resync",
        chunk=C.ChunkConfig(strategy=args.strategy,
                            contextual_header=args.contextual),
        embed_model=embed_model,
    )
    print(f"index: {cfg.index_dir.name}")
    chunks = read_chunks(cfg.chunks_path)
    print(f"current chunk file: {len(chunks):,} chunks")

    if not args.skip_hygiene:
        chunks, _, report = apply_hygiene(chunks)
        print(f"hygiene: -{report.n_foreign_removed} foreign, "
              f"{report.n_debris_cleaned} cleaned, "
              f"-{report.n_emptied_removed} emptied -> {len(chunks):,}")

    ref_chunks_path = C.PROJECT_ROOT / args.reference_chunks
    ref_vectors_path = C.PROJECT_ROOT / args.reference_vectors
    if not (ref_chunks_path.exists() and ref_vectors_path.exists()):
        raise SystemExit(
            f"reference snapshot missing:\n  {ref_chunks_path}\n  {ref_vectors_path}"
        )

    ref_chunks = read_chunks(ref_chunks_path)
    ref_vectors = np.load(ref_vectors_path)
    if len(ref_chunks) != ref_vectors.shape[0]:
        raise SystemExit(
            f"reference mismatch: {len(ref_chunks):,} chunks vs "
            f"{ref_vectors.shape[0]:,} vectors"
        )
    print(f"reference snapshot:  {len(ref_chunks):,} chunks / vectors")

    # A cached vector is valid only if the exact text that produced it is
    # unchanged — chunk_id alone is not enough, because it is derived from the
    # body text and ignores the citation header that also gets embedded.
    cached: dict[tuple[str, str], int] = {
        (c.chunk_id, c.embed_text(contextual=args.contextual)): i for i, c in enumerate(ref_chunks)
    }

    dim = ref_vectors.shape[1]
    vectors = np.zeros((len(chunks), dim), dtype=np.float32)
    missing: list[int] = []
    reused = 0
    for i, chunk in enumerate(chunks):
        hit = cached.get((chunk.chunk_id, chunk.embed_text(contextual=args.contextual)))
        if hit is None:
            missing.append(i)
        else:
            vectors[i] = ref_vectors[hit]
            reused += 1

    print(f"\n  reusing {reused:,} cached embeddings")
    print(f"  re-embedding {len(missing):,} changed chunks ...")

    if missing:
        from arabic_legal_rag.embeddings import Embedder

        embedder = Embedder(model_name=cfg.embed_model, device=args.device)
        new_vecs = embedder.encode(
            [chunks[i].embed_text(contextual=args.contextual) for i in missing],
            batch_size=args.batch_size,
            show_progress=True,
        )
        vectors[missing] = new_vecs
        embedder.unload()

    write_chunks(chunks, cfg.chunks_path)
    index_dir = cfg.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "dense_vectors.npy", vectors)

    chunk_ids = [c.chunk_id for c in chunks]
    print("  rebuilding FAISS ...")
    build_dense(vectors, chunk_ids, cfg.embed_model).save(index_dir)
    print("  rebuilding BM25 ...")
    bm25 = build_bm25([c.embed_text(contextual=args.contextual) for c in chunks], chunk_ids)
    bm25.save(index_dir)

    tagged = sum(1 for c in chunks if c.sub_law)
    meta_path = index_dir / "store_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update({
        "chunk_slug": cfg.chunk.slug(),
        "embed_model": cfg.embed_model,
        "dim": int(dim),
        "n_chunks": len(chunks),
        "vocab_size": len(bm25.vocab),
        "n_chunks_with_sub_law": tagged,
        "embeddings_reused": reused,
        "embeddings_recomputed": len(missing),
    })
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n  index rebuilt: {len(chunks):,} chunks "
          f"({tagged:,} carry sub-law provenance), vocab {len(bm25.vocab):,}")


if __name__ == "__main__":
    main()
