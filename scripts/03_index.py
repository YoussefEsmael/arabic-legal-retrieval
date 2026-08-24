"""Build dense + sparse indexes for a chunking strategy.

    python scripts/03_index.py --strategy article
    python scripts/03_index.py --strategy both --batch-size 16

Embedding runs on the GPU by default; override with --device cpu (or the
ALR_EMBED_DEVICE env var) if Ollama is holding VRAM. See the note in
src/arabic_legal_rag/embeddings.py for why the two never need to coexist.
"""

from __future__ import annotations

import argparse
import sys
import time

from arabic_legal_rag import config as C
from arabic_legal_rag.indexing import ChunkStore

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["fixed", "article", "both"], default="both")
    ap.add_argument("--force", action="store_true", help="re-embed even if vectors are cached")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    ap.add_argument("--embed-model", default=None,
                    help="HF id of the encoder (default: BAAI/bge-m3). Use "
                         "`gate` as a shorthand for the Arabic-native "
                         "GATE-AraBert-v1. Builds into its own index directory.")
    ap.add_argument("--contextual", action="store_true",
                    help="embed genre + subject alongside the citation; builds "
                         "into a separate `_ctx` index so the shipped one is "
                         "left intact for the A/B")
    args = ap.parse_args()

    embed_model = {None: C.EMBED_MODEL, "gate": C.EMBED_MODEL_GATE}.get(
        args.embed_model, args.embed_model
    )
    if embed_model != C.EMBED_MODEL:
        from arabic_legal_rag.embeddings import spec_for

        spec = spec_for(embed_model)
        print(f"encoder: {embed_model}  pooling={spec['pooling']}  "
              f"max_length={spec['max_length']}")

    strategies = ["fixed", "article"] if args.strategy == "both" else [args.strategy]
    for strategy in strategies:
        cfg = C.PipelineConfig(
            name=strategy,
            chunk=C.ChunkConfig(
                strategy=strategy, contextual_header=args.contextual
            ),
            embed_model=embed_model,
        )
        print(f"\n[{strategy}] -> {cfg.index_dir}")
        t0 = time.time()
        store = ChunkStore.build(
            cfg, force=args.force, batch_size=args.batch_size, device=args.device
        )
        print(
            f"  done in {time.time()-t0:.1f}s — {len(store):,} chunks, "
            f"dim={store.dense.dim}, vocab={len(store.bm25.vocab):,}"
        )


if __name__ == "__main__":
    main()
