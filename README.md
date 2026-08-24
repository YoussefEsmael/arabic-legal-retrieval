# Arabic Legal RAG — Egyptian law

A retrieval system over 2,434 Egyptian legal documents (statutes and Court of
Cassation rulings), built around an evaluation harness rather than around a
framework. Everything runs locally: no paid APIs, a 6GB laptop GPU, `$0` of
inference spend.

**Retrieval accuracy: recall@1 0.376 → 0.782** on 197 questions across 8 legal
domains, with paired bootstrap confidence intervals on every claim.

```
query → route → BM25 + dense → RRF → cross-encoder → ranking priors → confidence gate → grounded answer
```

---

## Results

Scored on `eval_set_current.jsonl` — 197 answerable questions, 8 legal domains.
Ground truth is anchored to Hugging Face source data, never to this project's own
output ([how](docs/evaluation.md#ground-truth-comes-from-upstream-data-never-from-this-project)).

| metric | baseline | shipped | delta | paired bootstrap (95% CI) |
|---|---|---|---|---|
| recall@1 | 0.376 | **0.782** | +40.6 pp | [+32.0, +49.2] p<0.001 |
| recall@5 | 0.655 | **0.919** | +26.4 pp | [+19.8, +33.0] p<0.001 |
| MRR@10 | 0.494 | **0.838** | +34.4 pp | [+27.8, +41.2] p<0.001 |
| article coverage@10 | 0.703 | **0.911** | +20.8 pp | [+15.0, +26.6] p<0.001 |
| mean tokens to reach the answer | 1,450 | **278** | −81% | — |

- **baseline** — 512-token fixed windows, dense retrieval only. The default every
  tutorial ships.
- **shipped** — article-boundary chunking, hybrid BM25 + dense with reciprocal rank
  fusion, `bge-reranker-v2-m3` cross-encoder, and three deterministic ranking priors.

Every design decision was selected using **criminal-law questions only**, because
that is all the seed dataset covered. The other seven domains are effectively held
out:

| domain | n | recall@1 | recall@5 |
|---|---|---|---|
| rent | 22 | 0.955 | 0.955 |
| civil procedure | 25 | 0.880 | 0.920 |
| criminal law *(tuned on)* | 33 | 0.879 | 0.939 |
| civil | 25 | 0.840 | 1.000 |
| commercial | 24 | 0.708 | 0.958 |
| personal status | 19 | 0.684 | 0.789 |
| evidence | 24 | 0.667 | 0.833 |
| labor | 25 | 0.600 | 0.920 |

Criminal law is not the strongest domain, so the pipeline did not overfit to it. The
spread is real (0.600–0.955), but recall@5 stays 0.789–1.000 throughout — the weaker
domains are *ranking* problems, not retrieval failures. The answer is in the candidate
set, just not first.

### What each change contributed

| configuration | chunking | retrieval | cross-encoder | priors | recall@1 | median query |
|---|---|---|---|---|---|---|
| `baseline` | fixed | dense | off | — | 0.376 | 0.20s |
| `ablation_bm25_only` | article | bm25 | off | — | 0.391 | **0.007s** |
| `ablation_article_chunk_only` | article | dense | off | — | 0.452 | 0.17s |
| `ablation_article_hybrid_norerank` | article | hybrid | off | — | 0.487 | 0.18s |
| `improved` | article | hybrid | **reorders** | off | 0.736 | 4.22s |
| **`improved_priors`** *(shipped)* | article | hybrid | reorders | **on** | **0.782** | 4.68s |

All rows scored on the same eval set with the same reranker, so they are directly
comparable — every run records a fingerprint of the ground truth it was scored
against, and the significance script refuses to pair runs whose fingerprints differ.

Worth noting: **BM25 alone on article chunks reaches 0.391 recall@1 in 7 ms/query** —
half the shipped system's rank-1 accuracy at 1/600th of the latency. Legal queries are
full of exact tokens (article numbers, law numbers, years). Any claim that dense
retrieval is necessary here has to beat that baseline first.

### Answer quality is the weak link, not retrieval

| | value |
|---|---|
| mean faithfulness | 0.845 |
| answers fully grounded | 56.1% |
| refused by the gate | 0 / 197 |

Roughly one claim in six is unsupported by the text the model was given. The judge is
the same 7B model that writes the answers, and it was validated against corruptions
with known labels: 75% detection overall but **50% on altered numbers**, which in
legal text are sentence lengths, fines and filing deadlines. Trust the citations over
the prose.

---

## What made the difference

Four things mattered more than the framework choice.

**1. Chunk on article boundaries, not fixed windows.** The corpus has **zero newline
characters** — 2,434 documents, mean 15,116 characters, single unbroken runs of text.
All structure has to be recovered from inline Arabic markers, and `مادة` means both
"Article N:" (a heading) and "article N of..." (a citation). Splitting on the second
form cuts a court ruling in half exactly where it cites a statute. Two signals
separate them: lexical context, and the fact that real headings are numbered
consecutively (98% monotonic vs 50% for citations). Result: **92.4% of chunks carry a
usable citation, against 0% for fixed windows.**

**2. The cross-encoder is the single largest contributor** (+24.9 pp recall@1) and the
most expensive (4.2s vs 0.18s per query). Picking it took two wrong answers first — a
four-example probe that chose the worst model of four, and a months-old claim in a
code comment that had only ever been tested against the wrong baseline.

**3. Ranking priors, diagnosed from the failures.** With recall@5 at 0.924 and
recall@1 at 0.736, the gap was ordering, not retrieval. Classifying what outranked the
right answer gave three cheap deterministic signals — citation matching, statute-vs-
ruling, edition currency — worth **+4.6 pp** (p=0.006) with no GPU cost.

**4. The corpus contains amended editions of the same statute.** Not duplicates —
successive versions, one of which is repealed. Deduplication was silently dropping
amended law, and **8 of 16** gold labels in the affected family pointed at superseded
text, so the metric was rewarding citation of repealed law.

Each of these, and the four ideas that were measured and rejected, is in
[docs/findings.md](docs/findings.md).

---

## Honest limits

- **The guardrail's specificity was 61.9%, not the 100% originally reported.** Eight
  hand-written negatives were too easy; 34 verified adversarial ones exposed it.
  Recalibrated: **95.4% sensitivity / 100% specificity** over 197 answerable and 42
  out-of-scope questions. The specificity still rests on 42 negatives written by one
  person. [Details](docs/findings.md#the-guardrail-was-619-specific-not-100).
- **197 questions resolve effects down to ~10 pp.** A 5 pp gain would be invisible
  here. This, not the retriever, is what limits the next round of work.
- **Half the eval questions are LLM-drafted**, filtered for lexical leakage (median
  overlap 0.26) and checked for question–article correspondence. A hand-written set by
  a lawyer would be strictly better.
- **The eval covers 19 laws across 8 domains, not 1,997.** Retrieval always runs
  against the full corpus, so the haystack is full-size; the needles are clustered.
- **Interactive use requires a GPU.** Reranking 15 candidates costs 25.3s on CPU
  against 2.0s on GPU, and every cheaper alternative was measured and costs more than
  it saves.

Full list: [docs/evaluation.md#limitations](docs/evaluation.md#limitations).

---

## Running it

Requires [Ollama](https://ollama.com) and Python 3.10+.

```bash
pip install -e ".[dev]"
```

```bash
pytest -q
```

Tests need no GPU, no network and no corpus — 331 of them.

### The demo

One HTTP service, no notebook and no Streamlit: a FastAPI app that streams the
citations before the prose, because the citations are the part worth trusting.

```bash
docker compose up --build
```

Or against a local checkout with indexes already built:

```bash
uvicorn arabic_legal_rag.api.app:app --port 8000
```

Then open `http://localhost:8000`. `/readyz` stays false through a ~45s model
warm-up; the page ships four example questions, each verified to clear the
confidence gate by `scripts/27_verify_demo_examples.py`.

What a query actually looks like — `ما هي عقوبة السرقة بالإكراه؟` (*what is the
penalty for robbery with force?*):

| the user sees | median |
|---|---|
| the 5 cited articles | 6.6s |
| first words of the answer | 13.1s |
| complete answer | 28.2s |

It retrieves Penal Code **article 314** at rank 1 (rerank `+4.97`, dense `0.700`,
BM25 `22.28` — the UI shows all three). Rank 2 is the *same article 314* from a
superseded edition of the same code, which is the edition problem
([docs/findings.md](docs/findings.md#the-corpus-contains-amended-editions-and-the-eval-was-rewarding-repealed-law))
visible in a single screen: the current text says `السجن المشدد`, the repealed one
says `الأشغال الشاقة`.

Building the pipeline from scratch takes ~2 hours on a GTX 1660 Ti, almost all of it
indexing:

```bash
python scripts/01_ingest.py && python scripts/02_chunk.py --strategy both && python scripts/03_index.py --strategy both
```

Full instructions, the HTTP API surface and the latency breakdown are in
[docs/deployment.md](docs/deployment.md).

---

## Repository layout

```
src/arabic_legal_rag/
  config.py          frozen experiment configs, serialised into every result file
  arabic.py          normalisation + tokenisation for the lexical arm
  chunking/
    segment.py       heading-vs-citation discrimination  ← the core decision
    article.py       structure-aware chunker
    fixed.py         fixed-window baseline
  indexing/
    sparse.py        precomputed BM25 weight matrix
    dense.py         FAISS exact inner product
  editions.py        amended-edition families + which text is in force
  retrieval/
    fusion.py        reciprocal rank fusion
    priors.py        deterministic ranking priors, diagnosed from failures
    retriever.py     the facade everything above talks to
  agent/
    nodes.py         route / retrieve / gate / generate as pure functions
    graph.py         LangGraph composition
    guardrail.py     confidence gate + threshold calibration
  api/               FastAPI service, streaming, health/readiness
  evaluation/
    seed.py          HF-anchored ground truth
    metrics.py       recall, MRR, nDCG, coverage, budget-matched recall
    significance.py  bootstrap CIs + paired tests
    judge.py         faithfulness + validation of the judge itself
scripts/             01–27, the pipeline and every experiment, in order
tests/               331 tests, no GPU or network required
reports/             generated markdown — regenerate, don't hand-edit
results/             raw JSON per run, full config + ground-truth fingerprint embedded
docs/                design notes, findings, evaluation methodology
```

### Documentation

| | |
|---|---|
| [docs/how-it-works.md](docs/how-it-works.md) | the pipeline stage by stage, and why each stage exists |
| [docs/findings.md](docs/findings.md) | results that were not what I expected, including the ones that cost me a published claim |
| [docs/evaluation.md](docs/evaluation.md) | how ground truth is built, what was measured, what the numbers can support |
| [docs/deployment.md](docs/deployment.md) | setup, HTTP API, Docker, latency |
| [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) | the project in order, in plain language |

---

## Data and models

| | source | licence |
|---|---|---|
| corpus | [`dataflare/egypt-legal-corpus`](https://huggingface.co/datasets/dataflare/egypt-legal-corpus) | MIT |
| eval seed | [`fr3on/eg-legal-instruction-following`](https://huggingface.co/datasets/fr3on/eg-legal-instruction-following) | Apache 2.0 |
| embeddings | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | MIT |
| cross-encoder | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | MIT |
| generation / judge | `qwen2.5:7b-instruct-q4_K_M` via Ollama | Apache 2.0 |

Evaluated and rejected: [`GATE-AraBert-v1`](https://huggingface.co/Omartificial-Intelligence-Space/GATE-AraBert-v1)
(embedder, significantly worse on 3 of 6 metrics),
[`Namaa-ARA-Reranker-V1`](https://huggingface.co/NAMAA-Space/Namaa-ARA-Reranker-V1)
(−8.6 pp), [`bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base),
[`Mizan-Rerank-v1`](https://huggingface.co/ALJIACHI/Mizan-Rerank-v1) (worse than no
reranker at all).

**This is not legal advice.** It is a retrieval system over a public corpus of
Egyptian legal texts. Licensed MIT — see [LICENSE](LICENSE).
