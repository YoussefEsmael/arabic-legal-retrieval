"""Dense vector index (FAISS, exact inner product).

``IndexFlatIP`` — exhaustive search, no approximation. At 42k chunks a brute
force scan is ~1ms, so an IVF/HNSW index would trade recall for a speedup this
corpus does not need. More importantly, an approximate index would blur the
thing being measured: when the eval shows a recall difference between two
configurations, that difference should come from chunking and fusion, not from
ANN error. Exactness here keeps the experiment clean.

Vectors are L2-normalised upstream, so inner product == cosine similarity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class DenseIndex:
    index: "faiss.Index"  # noqa: F821
    chunk_ids: list[str]
    dim: int
    model_name: str

    @property
    def n_docs(self) -> int:
        return int(self.index.ntotal)

    def search(self, query_vec: np.ndarray, k: int = 20) -> list[tuple[int, float]]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1).astype(np.float32))
        scores, idx = self.index.search(q, min(k, self.n_docs))
        return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]

    def search_batch(self, query_vecs: np.ndarray, k: int = 20) -> list[list[tuple[int, float]]]:
        q = np.ascontiguousarray(query_vecs.astype(np.float32))
        scores, idx = self.index.search(q, min(k, self.n_docs))
        return [
            [(int(i), float(s)) for i, s in zip(row_i, row_s) if i >= 0]
            for row_i, row_s in zip(idx, scores)
        ]

    def save(self, directory: Path) -> None:
        import faiss

        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "dense.faiss"))
        (directory / "dense_meta.json").write_text(
            json.dumps({"dim": self.dim, "model_name": self.model_name, "n": self.n_docs}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path, chunk_ids: list[str]) -> "DenseIndex":
        import faiss

        index = faiss.read_index(str(directory / "dense.faiss"))
        meta = json.loads((directory / "dense_meta.json").read_text(encoding="utf-8"))
        return cls(
            index=index,
            chunk_ids=chunk_ids,
            dim=meta["dim"],
            model_name=meta["model_name"],
        )


def build_dense(
    vectors: np.ndarray, chunk_ids: list[str], model_name: str
) -> DenseIndex:
    import faiss

    if vectors.shape[0] != len(chunk_ids):
        raise ValueError(
            f"vector/id count mismatch: {vectors.shape[0]} vs {len(chunk_ids)}"
        )
    dim = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(vectors.astype(np.float32)))
    return DenseIndex(index=index, chunk_ids=chunk_ids, dim=dim, model_name=model_name)
