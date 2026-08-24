# Measuring retrieval in a language with no benchmark

Arabic legal retrieval has no benchmark. No MS MARCO, no BEIR task, no labelled
query–passage set for Egyptian law. So the first question was not *which retriever is
best* but **by what measurement would I know?**

This repository is the answer to that question, plus the retrieval system it was used
on. Building trustworthy ground truth took longer than building the retriever, and it
is the part that transfers.

**What the method caught, on a system I had already convinced myself was right:**

| | I had concluded | measurement said |
|---|---|---|
| cross-encoder choice | a model that looked excellent on 4 hand-picked examples | **worst of 4** at n=398 — worse than no reranker |
| "the Arabic-native reranker wins" | written in a config comment for weeks | only ever tested against the *wrong baseline*; **loses by 8.6 pp** to `bge-reranker-v2-m3` |
| Arabic-native embedder | better tokenisation, so better retrieval | **significantly worse** than its multilingual base on 3 of 6 metrics |
| prefix-only stemming | defended in a code comment on linguistic grounds | **lost by 13.8 pp** to CAMeL lemmatisation |
| confidence gate | **100%** sensitivity and specificity | **61.9%** specificity once the negatives got harder |
| contextual enrichment, HyDE, multi-query | three well-motivated additions | all **rejected**; two significantly worse |

Six of those are corrections to something already written down. That ratio is the
argument for the method — details in [docs/methodology.md](docs/methodology.md) and
[docs/findings.md](docs/findings.md).

The system the method was tested on moved **recall@1 from 0.376 to 0.782**.

---

## The measurement problem, in nine parts

Each is a general technique, instantiated here, with what it actually caught. Full
treatment in [docs/methodology.md](docs/methodology.md).

| | technique | what it caught here |
|---|---|---|
| 1 | **Anchor ground truth outside the system under test** — labels from an independent dataset, located in the corpus by substring search (512 articles, 92.6%) | the project compares two chunkers; a label from either would have decided the comparison in advance |
| 2 | **Make the target invariant to what you're comparing** — four probe keys sampled through each article, not its opening line | an opening-line test silently rewards whichever chunker starts chunks where articles start |
| 3 | **Control leakage in model-drafted questions** — reject on shared-word runs and token overlap; check question–article correspondence | 1 of 34 drafts rejected, 8 of 164 dropped for drift; median overlap **0.26**, published rather than buried |
| 4 | **Fingerprint the ground truth** — runs record *what correct meant*; refuse to pair across definitions | two eval sets share every question id and differ only in gold; nothing else separates them |
| 5 | **Verify negatives, don't trust them** — screen each against the corpus before calling it out of scope | 6 of 40 rejected because the corpus *can* answer them; 2 of the original 8 were simply wrong |
| 6 | **Find the confound your metric hides** — `recall@k` favours bigger chunks, so measure at a fixed token budget | the answer reached in **278 tokens vs 1,450**; 91.4% vs 47.7% inside a 1,024-token budget |
| 7 | **State what you cannot measure** — MDE ~9.9 pp at n=197, printed on every report | a +21.2 pp result reported as "effect size uncertain" because the interval touched zero |
| 8 | **Distinguish a regression from no effect** — four verdicts, not two | five of six metrics in one comparison were significant *regressions* labelled "not established" |
| 9 | **Notice when the domain redefines correctness** — read the data, not just the metrics | **8 of 16** gold labels pointed at *repealed* law; the metric was rewarding citing superseded text |

---

## The system it was tested on

A retrieval pipeline over 2,434 Egyptian legal documents — statutes and Court of
Cassation rulings, 42,502 chunks. Everything runs locally: no paid APIs, a 6GB laptop
GPU, `$0` of inference spend.

```
query → route → BM25 + dense → RRF → cross-encoder → ranking priors → confidence gate → grounded answer
```

197 answerable questions across 8 legal domains, paired bootstrap CIs on every claim:

| metric | baseline | shipped | delta | 95% CI |
|---|---|---|---|---|
| recall@1 | 0.376 | **0.782** | +40.6 pp | [+32.0, +49.2] p<0.001 |
| recall@5 | 0.655 | **0.919** | +26.4 pp | [+19.8, +33.0] p<0.001 |
| MRR@10 | 0.494 | **0.838** | +34.4 pp | [+27.8, +41.2] p<0.001 |
| article coverage@10 | 0.703 | **0.911** | +20.8 pp | [+15.0, +26.6] p<0.001 |
| mean tokens to reach the answer | 1,450 | **278** | −81% | — |

**baseline** is 512-token fixed windows with dense-only retrieval — the default every
tutorial ships.

Every design decision was selected on **criminal-law questions only**, because that is
all the seed dataset covered. The other seven domains are effectively held out:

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

Criminal law is not the strongest domain, so the pipeline did not overfit to it.
recall@5 stays 0.789–1.000 throughout, so the weak domains are *ranking* problems, not
retrieval failures — the answer is in the candidate set, just not first.

### What each component contributed

| configuration | recall@1 | median query |
|---|---|---|
| `baseline` — fixed chunks, dense only | 0.376 | 0.20s |
| `ablation_bm25_only` — article chunks, BM25 only | 0.391 | **0.007s** |
| `ablation_article_chunk_only` — article chunks, dense | 0.452 | 0.17s |
| `ablation_article_hybrid_norerank` — + BM25, RRF | 0.487 | 0.18s |
| `improved` — + `bge-reranker-v2-m3` reordering | 0.736 | 4.22s |
| **`improved_priors`** *(shipped)* — + deterministic priors | **0.782** | 4.68s |

Worth noting: **BM25 alone on article chunks reaches 0.391 in 7 ms/query** — half the
final system's rank-1 accuracy at 1/600th of the latency. Legal queries are full of
exact tokens. Any claim that dense retrieval is necessary has to beat that first.

The one genuinely domain-specific piece of engineering is the segmenter. The corpus has
**zero newline characters** — 2,434 documents, mean 15,116 characters, single unbroken
runs of text — and `مادة` means both "Article 2:" (a heading) and "article 549 of" (a
citation), 8,409 definite against 11,201 bare occurrences. Splitting on the wrong one
cuts a ruling in half exactly where it quotes a statute. Two signals separate them:
lexical context, and the fact that real headings count upward (98% monotonic vs 50%).
Result: **92.4% of chunks carry a usable citation, against 0% for fixed windows.**
Details in [docs/how-it-works.md](docs/how-it-works.md).

### Where it is weak

Answer generation, not retrieval. Faithfulness is **0.845** with only **56% of answers
fully grounded** — roughly one claim in six unsupported by the text the model was
given. The judge measuring that is the same model family that writes the answers; it
was validated against corruptions with known labels and catches only **50% of altered
numbers**, which in legal text are sentence lengths, fines and deadlines. Trust the
citations over the prose.

This is stated plainly because it is the honest read of the project: the measurement
discipline improved the component it was pointed at, and the weakest link is one it was
pointed at once.

---

## Try it

One HTTP service — FastAPI, streaming the citations before the prose, because the
citations are the part worth trusting.

```bash
docker compose up --build
```

Or against a local checkout with indexes already built:

```bash
uvicorn arabic_legal_rag.api.app:app --port 8000
```

Open `http://localhost:8000`. `/readyz` stays false through a ~45s model warm-up. The
page ships four example questions, each verified to clear the confidence gate by
`scripts/27_verify_demo_examples.py`.

For `ما هي عقوبة السرقة بالإكراه؟` (*penalty for robbery with force?*) it retrieves
Penal Code **article 314** at rank 1 — rerank `+4.97`, dense `0.700`, BM25 `22.28`, all
three shown in the UI. Rank 2 is *the same article 314* from a superseded edition: the
current text says `السجن المشدد`, the repealed one `الأشغال الشاقة`. The edition
problem from §9, visible in one screen.

| the user sees | median |
|---|---|
| the 5 cited articles | 6.6s |
| first words of the answer | 13.1s |
| complete answer | 28.2s |

---

## Running it

Requires [Ollama](https://ollama.com) and Python 3.10+.

```bash
pip install -e ".[dev]"
```

```bash
pytest -q
```

331 tests, no GPU, no network, no corpus required. Building the pipeline from scratch
takes ~2 hours on a GTX 1660 Ti, almost all of it indexing:

```bash
python scripts/01_ingest.py && python scripts/02_chunk.py --strategy both && python scripts/03_index.py --strategy both
```

Full instructions, the HTTP API surface and the latency breakdown:
[docs/deployment.md](docs/deployment.md).

---

## Repository layout

```
src/arabic_legal_rag/
  config.py          frozen experiment configs, serialised into every result file
  arabic.py          two-tier normalisation: light for the embedder, aggressive for BM25
  chunking/
    segment.py       heading-vs-citation discrimination  ← the core domain decision
    article.py       structure-aware chunker
    fixed.py         fixed-window baseline
  indexing/
    sparse.py        precomputed BM25 weight matrix, not rank_bm25
    dense.py         FAISS exact inner product
  editions.py        amended-edition families + which text is in force
  retrieval/
    fusion.py        reciprocal rank fusion
    priors.py        deterministic ranking priors, diagnosed from failures
  agent/
    nodes.py         route / retrieve / gate / generate as pure functions
    guardrail.py     confidence gate + threshold calibration
  api/               FastAPI service, SSE streaming, health/readiness split
  evaluation/
    seed.py          externally-anchored ground truth        ← §1, §2
    metrics.py       recall, MRR, nDCG, coverage, budget-matched recall  ← §6
    significance.py  bootstrap CIs, paired tests, four verdicts  ← §7, §8
    runner.py        ground-truth fingerprinting             ← §4
    judge.py         faithfulness + validation of the judge itself
scripts/             01–27, the pipeline and every experiment, in order
tests/               331 tests, no GPU or network required
reports/             generated markdown — regenerate, never hand-edit
results/             raw JSON per run, config + ground-truth fingerprint embedded
```

### Documentation

| | |
|---|---|
| [docs/methodology.md](docs/methodology.md) | **start here** — building an eval set when no benchmark exists, by technique |
| [docs/findings.md](docs/findings.md) | results that contradicted something I had already concluded |
| [docs/how-it-works.md](docs/how-it-works.md) | the system under test, stage by stage |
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

Evaluated and rejected, with measurements:
[`GATE-AraBert-v1`](https://huggingface.co/Omartificial-Intelligence-Space/GATE-AraBert-v1)
(embedder, significantly worse on 3 of 6 metrics),
[`Namaa-ARA-Reranker-V1`](https://huggingface.co/NAMAA-Space/Namaa-ARA-Reranker-V1)
(−8.6 pp), [`bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base),
[`Mizan-Rerank-v1`](https://huggingface.co/ALJIACHI/Mizan-Rerank-v1) (worse than no
reranker at all).

**This is not legal advice.** It is a retrieval system over a public corpus of Egyptian
legal texts. Licensed MIT — see [LICENSE](LICENSE).
