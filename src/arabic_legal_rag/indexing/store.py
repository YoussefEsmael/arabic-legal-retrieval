"""The index bundle: chunks + dense vectors + BM25, built and loaded together.

Both index arms are keyed by *position* in the chunk list, so a chunk id is
never needed on the hot path and the two arms can be fused by integer id. The
chunk list is persisted alongside the indexes so that a store loaded from disk
is self-describing — you cannot accidentally pair an index with a chunk set it
was not built from, because they live in the same directory keyed by the
chunking config's slug.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import config as C
from ..chunking.base import Chunk, read_chunks
from .dense import DenseIndex, build_dense
from .sparse import BM25Index, build_bm25


@dataclass
class ChunkStore:
    chunks: list[Chunk]
    dense: DenseIndex | None
    bm25: BM25Index | None
    directory: Path
    #: Whether the indexed text carried the genre/subject prefix. Persisted and
    #: read back so the cross-encoder is shown the same text that was indexed —
    #: reranking a passage that differs from its embedded form would score a
    #: string the retriever never saw.
    contextual_header: bool = False

    def __post_init__(self) -> None:
        self._by_id = {c.chunk_id: i for i, c in enumerate(self.chunks)}

    def __len__(self) -> int:
        return len(self.chunks)

    def position(self, chunk_id: str) -> int | None:
        return self._by_id.get(chunk_id)

    def get(self, pos: int) -> Chunk:
        return self.chunks[pos]

    # ------------------------------------------------------------------

    @staticmethod
    def _vectors_path(directory: Path) -> Path:
        return directory / "dense_vectors.npy"

    @classmethod
    def build(
        cls,
        cfg: C.PipelineConfig,
        *,
        force: bool = False,
        batch_size: int = 8,
        device: str | None = None,
    ) -> "ChunkStore":
        directory = cfg.index_dir
        directory.mkdir(parents=True, exist_ok=True)

        chunks_path = cfg.chunks_path
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"{chunks_path} not found — run scripts/02_chunk.py first"
            )
        chunks = read_chunks(chunks_path)
        chunk_ids = [c.chunk_id for c in chunks]
        ctx = cfg.chunk.contextual_header
        stats: dict[str, float] = {"n_chunks": len(chunks)}

        # -- dense -----------------------------------------------------
        vec_path = cls._vectors_path(directory)
        if vec_path.exists() and not force:
            vectors = np.load(vec_path)
            print(f"  reusing cached vectors {vectors.shape}")
        else:
            from ..embeddings import Embedder

            embedder = Embedder(model_name=cfg.embed_model, device=device)
            texts = [c.embed_text(contextual=ctx) for c in chunks]
            print(f"  embedding {len(texts):,} chunks on {embedder.device} ...")
            t0 = time.time()
            vectors = embedder.encode(texts, batch_size=batch_size, show_progress=True)
            stats["embed_seconds"] = round(time.time() - t0, 1)
            np.save(vec_path, vectors)
            embedder.unload()

        dense = build_dense(vectors, chunk_ids, cfg.embed_model)
        dense.save(directory)

        # -- sparse ----------------------------------------------------
        print(f"  building BM25 over {len(chunks):,} chunks ...")
        t0 = time.time()
        bm25 = build_bm25([c.embed_text(contextual=ctx) for c in chunks], chunk_ids)
        stats["bm25_seconds"] = round(time.time() - t0, 1)
        stats["vocab_size"] = len(bm25.vocab)
        bm25.save(directory)

        (directory / "store_meta.json").write_text(
            json.dumps(
                {
                    "chunk_slug": cfg.chunk.slug(),
                    "chunks_path": str(chunks_path),
                    "contextual_header": ctx,
                    "embed_model": cfg.embed_model,
                    "dim": dense.dim,
                    **stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return cls(chunks=chunks, dense=dense, bm25=bm25, directory=directory,
                   contextual_header=ctx)

    @classmethod
    def load(cls, cfg: C.PipelineConfig, *, need_dense: bool = True,
             need_sparse: bool = True) -> "ChunkStore":
        directory = cfg.index_dir
        meta_path = directory / "store_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"no index at {directory} — run scripts/03_index.py --strategy "
                f"{cfg.chunk.strategy}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = read_chunks(cfg.chunks_path)
        chunk_ids = [c.chunk_id for c in chunks]
        dense = DenseIndex.load(directory, chunk_ids) if need_dense else None
        bm25 = BM25Index.load(directory, chunk_ids) if need_sparse else None
        return cls(chunks=chunks, dense=dense, bm25=bm25, directory=directory,
                   contextual_header=bool(meta.get("contextual_header", False)))
