# Retrieval evaluation — baseline vs improved

Eval set: **197** retrieval-answerable questions, ground truth anchored to Hugging Face source data (see `evaluation/seed.py`).

## What changed

| | baseline | improved |
|---|---|---|
| chunking | `fixed` (512 tok, 64 overlap) | `article` (legal-structure boundaries) |
| retrieval | `dense` | `hybrid` (BM25 + dense, RRF) |
| reranker | no | yes |

## Results

| metric | baseline | improved | delta |
|---|---|---|---|
| recall@1 | 0.376 | 0.736 | +36.0 pp |
| recall@3 | 0.574 | 0.888 | +31.5 pp |
| recall@5 | 0.655 | 0.924 | +26.9 pp |
| recall@10 | 0.787 | 0.939 | +15.2 pp |
| MRR@1 | 0.376 | 0.736 | +36.0 pp |
| MRR@3 | 0.459 | 0.803 | +34.4 pp |
| MRR@5 | 0.477 | 0.811 | +33.4 pp |
| MRR@10 | 0.494 | 0.813 | +31.9 pp |
| nDCG@10 | 0.563 | 0.844 | +28.1 pp |
| doc recall@5 | 0.244 | 0.335 | +9.1 pp |
| article coverage@10 | 0.703 | 0.915 | +21.2 pp |

## Budget-matched comparison (the one that counts)

`recall@k` flatters whichever strategy makes bigger chunks — a 512-token window is ~2.5x an article chunk, so at k=5 the baseline is handed far more text. What constrains the real system is the LLM's context window, measured in tokens. These rows give both configurations the **same token budget** and ask which one puts the answer inside it.

| context budget | baseline | improved | delta |
|---|---|---|---|
| recall @ 1,024 tokens | 0.477 | 0.914 | +43.7 pp |
| recall @ 2,560 tokens | 0.655 | 0.939 | +28.4 pp |
| recall @ 5,120 tokens | 0.787 | 0.939 | +15.2 pp |

Mean context tokens needed to reach the answer: baseline **1,450**, improved **296** — **80% fewer** context to reach the same answer.

Median query latency: baseline 0.255s, improved 4.767s.

`article coverage@10` is the fraction of each gold article's sampled probes present in the retrieved set. It is the metric that isolates the chunking change: a strategy can hit recall on a fragment of an article while leaving most of the provision unretrieved, and the generator then answers from half a law.

## Per-domain breakdown

All tuning was done on criminal law; the remaining domains are effectively held out. A large gap here would mean the headline is optimistic.

| domain | n | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|---|
| criminal_law | 33 | 0.788 | 0.939 | 0.858 |
| civil | 25 | 0.760 | 0.960 | 0.864 |
| civil_procedure | 25 | 0.800 | 0.920 | 0.853 |
| labor | 25 | 0.520 | 0.920 | 0.671 |
| commercial | 24 | 0.750 | 0.958 | 0.819 |
| evidence | 24 | 0.625 | 0.833 | 0.705 |
| rent | 22 | 0.955 | 0.955 | 0.955 |
| personal_status | 19 | 0.684 | 0.895 | 0.765 |
