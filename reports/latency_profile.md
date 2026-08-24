# Latency profile — which stage is worth attacking

Config `improved`, 25 queries, embedding on `cpu`, cross-encoder on `cuda`, pool 30.

| stage | median | share of query |
|---|---|---|
| `embed_query` | 193 ms | 6.0% |
| `dense_search` | 217 ms | 6.7% |
| `bm25_search` | 2 ms | 0.1% |
| `rerank` | 2815 ms | 86.8% |
| `other` | 18 ms | 0.6% |
| **total** | **3245 ms** | 100% |

## Padding waste in the cross-encoder

| batching order | tokens that are padding |
|---|---|
| arrival order (was) | **51%** |
| length order (now) | **32%** |

Batches pad to their longest member, so one 640-token chunk sharing a batch with short articles makes every pair in that batch cost as much as the longest. Grouping by length first recovers most of that **without changing a single score** — a cross-encoder logit depends only on its own (query, passage) pair, never on batch composition. The embedder had always done this; the reranker simply never did.

