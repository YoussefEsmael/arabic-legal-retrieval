# Running and deploying

## Local development

You need [Ollama](https://ollama.com) and Python 3.10+.

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
```

```bash
pip install -e ".[dev]"
```

Build the pipeline in order. Indexing is the slow step, about 2 hours on a GTX 1660 Ti for
both chunking strategies. Everything else runs in minutes.

```bash
python scripts/01_ingest.py --show-markers
python scripts/02_chunk.py --strategy both --inspect 0
python scripts/03_index.py --strategy both
python scripts/04_build_evalset.py --draft --n 34 --promote
python scripts/05_run_eval.py --ablation --device cpu --rerank-device cuda
python scripts/06_calibrate_gate.py --device cpu --rerank-device cuda
python scripts/07_eval_generation.py --calibrate-judge --answers
```

The analysis layer reads saved results and needs no GPU:

```bash
python scripts/09_failure_analysis.py && python scripts/10_significance.py
```

Interactive use, including the guardrail regression battery:

```bash
python scripts/08_chat.py --smoke -v
```

Check that the demo's example questions still clear the gate. They are hand-written and
they live in an HTML file, so nothing else would catch it if a retrieval or threshold
change pushed one below the line:

```bash
python scripts/27_verify_demo_examples.py --rerank-device cuda
```

> **On Windows**, set `HF_HUB_DISABLE_SYMLINKS=1` before downloading models.
> `huggingface_hub` symlinks blobs into snapshot directories by default, which needs
> Developer Mode or admin rights and otherwise fails with `OSError: [WinError 1314]`
> *after* the download finishes.

## The HTTP service

`src/arabic_legal_rag/api/` is a FastAPI app over the same agent the eval path uses.

| route | what it does |
|---|---|
| `GET /` | minimal single-page UI |
| `GET /health` | liveness, the process is up |
| `GET /readyz` | readiness, models resident and indexes mounted, with a readable reason when false |
| `GET /config` | the running configuration, so a result can be traced back to it |
| `POST /query` | question in, answer plus citations plus gate trace out |
| `POST /query/stream` | the same, as server-sent events |

Liveness and readiness are separate because they answer different questions. The service
pays a one-off warm-up so the first visitor does not. Without it the cross-encoder loads
inside their request and the first query absorbs the whole cost. An orchestrator should
hold traffic until `/readyz` is true.

I measured warm-up at **42.5s, 45.3s and 48.3s** across three cold starts on a GTX 1660 Ti,
covering the embedder, the cross-encoder and a generator ping. `/readyz` reports the actual
figure for the running process in `warmup_seconds`, so you never have to trust this number:

```bash
curl localhost:8000/readyz
# {"ready":true,"models_loaded":["embedder","reranker","llm"],"warmup_seconds":48.3}
```

Warming with a greeting does not work. The router sends it away from retrieval, so the
reranker is never touched and the cost just moves to query one.

## Docker

```bash
docker compose up --build
curl localhost:8000/readyz     # false until models load, about 45s
open http://localhost:8000
```

Two containers, because they have different lifecycles. Ollama holds the generation model
and is slow to warm, while the API gets rebuilt every time the source changes. Keeping them
separate means a code change does not evict a 4.7GB model from memory.

Both request the GPU. On a 6GB card they coexist without contention. Generation throughput
is unchanged by the cross-encoder's residency (27.9 against 25.9 tok/s on distinct
prompts), which was worth checking because the opposite is widely assumed.

**Indexes (about 900MB) and the corpus are volume-mounted, not baked in.** They are
reproducible from `scripts/01-03` and would make the image unmanageable. The service
reports `/readyz: false` with a reason if they are missing, instead of crash-looping.

Two build failures are recorded in the Dockerfile's comments because both were silent.
Ubuntu 22.04's setuptools 59.6 ignores PEP 621 `[project]` tables and builds a 961-byte
`UNKNOWN-0.0.0` wheel **with exit code 0**. And `config.py`'s project-root auto-detection
resolves to `site-packages` under a non-editable install. Both give you a green build and a
dead container. There is now an import check in the build itself.

## This needs a GPU, and that is a finding

An earlier Dockerfile targeted a free CPU-only Hugging Face Space. Measured, that target
does not work. Reranking 15 candidates costs **25.3s on CPU against 2.0s on GPU**, which
makes a CPU demo about 40s per query.

I measured every alternative and each one costs more than it saves:

| option | gain | cost |
|---|---|---|
| INT8 dynamic quantisation | 1.71x (28.6s to 16.8s) | shifts scores by up to **1.615**, which is larger than the confidence gate's entire separation margin |
| 5-candidate pool | 7.5x | -6.1 pp recall@1 |
| drop the cross-encoder | 15x | -24.9 pp recall@1 |

**Interactive use requires a GPU.** Saying that is more useful than shipping a demo that
technically loads and takes forty seconds to answer. The image is CUDA-based and says so.

## Latency

86.8% of query time is the cross-encoder
([`reports/latency_profile.md`](../reports/latency_profile.md)):

| stage | median | share |
|---|---|---|
| `embed_query` | 193 ms | 6.0% |
| `dense_search` | 217 ms | 6.7% |
| `bm25_search` | **2 ms** | 0.1% |
| `rerank` | 2,815 ms | **86.8%** |
| total | 3,245 ms | |

So the only knob that matters is pool size
([`reports/latency_sweep.md`](../reports/latency_sweep.md)):

| candidates | recall@1 | recall@5 | ms/query | speedup |
|---|---|---|---|---|
| 30 (eval path) | 0.555 | 0.796 | 5,428 | 1.0x |
| **15 (demo path)** | **0.538** | 0.731 | **2,228** | **2.4x** |
| 10 | 0.530 | 0.688 | 1,760 | 3.1x |
| 5 | 0.482 | 0.603 | 728 | 7.5x |

At 15 candidates recall@1 is statistically indistinguishable from 30 (-1.8 pp, interval
[-5.0, +1.3]) for a 2.4x speedup, so `config.DEMO` uses it. It is not free. recall@5 falls
from 0.796 to 0.731 and the generator gets fed the top 5, which is why the eval path keeps
the full pool. Below 10 the loss becomes statistically detectable.

This sweep also caught a bug in my own analysis code. The significance helper tested "is B
better than A", which quietly labelled a -7.3 pp regression as "no detectable loss",
because a negative delta trivially fails a test for improvement.

### What a user actually gets

The demo config serves a 15-candidate pool, so this is what it really delivers, measured on
the same 197 questions:

| | demo | eval path |
|---|---|---|
| recall@1 | 0.766 | 0.782 |
| recall@5 | 0.898 | 0.919 |
| retrieval latency (GPU) | 2.2s median | 4.7s |

End to end, streamed, measured against the running service on a GTX 1660 Ti with Ollama on
the same card, over the four example questions with `qwen2.5:3b`:

| what you see | median | range |
|---|---|---|
| the 5 cited articles | **6.6s** | 6.0 to 8.0s |
| first words of the answer | **13.1s** | 12.0 to 16.9s |
| complete answer | **28.2s** | 19.8 to 32.8s |

To reproduce, use `scripts/27_verify_demo_examples.py` for the retrieval half, or time the
SSE events from `/query/stream` directly. Completion time varies the most, because it
depends on how long an answer the generator decides to write.

**The dev model is not the demo model.** Evaluation uses Qwen2.5-7B. The demo uses
`qwen2.5:3b` so answers arrive at a latency a visitor will actually wait through. Retrieval
is identical, same chunks, same indexes, same gate, so what the demo demonstrates is what I
measured. Only answer fluency differs.

## Memory

**bge-m3 and Qwen2.5-7B do not fit in 6GB together** (about 2.5GB plus about 4.7GB). They
never need to. Indexing is a batch job that finishes before any generation, and at query
time only a single short query gets embedded, which is fast enough on CPU. The default is
GPU for corpus encoding, CPU for query encoding, and Ollama keeps the GPU during agent
runs.
