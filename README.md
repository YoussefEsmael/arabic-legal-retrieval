# Arabic legal retrieval, and how I measured it

There is no benchmark for Arabic legal retrieval. No MS MARCO, no BEIR task, nothing
labelled for Egyptian law. So before I could ask which retriever was best, I had to
build something that could tell me.

That took longer than building the retriever. It is also the part I would reuse on a
different problem, so it is what this repo leads with.

## What the measurement caught me on

Six things I had already decided, and written down, turned out to be wrong:

| | what I thought | what the measurement said |
|---|---|---|
| cross-encoder choice | a model that looked great on 4 examples I picked | worst of 4 at n=398, worse than using no reranker |
| "the Arabic reranker wins" | sat in a config comment for weeks | I had only tested it against the wrong baseline. It loses to `bge-reranker-v2-m3` by 8.6 pp |
| Arabic-native embedder | better tokenisation should mean better retrieval | significantly worse than its multilingual base on 3 of 6 metrics |
| prefix-only stemming | I defended it in a code comment on linguistic grounds | lost to CAMeL lemmatisation by 13.8 pp |
| the confidence gate | 100% sensitivity and 100% specificity | 61.9% specificity once I wrote harder negatives |
| contextual enrichment, HyDE, multi-query | three reasonable ideas | all rejected. Two were significantly worse |

That is the argument for the method. Details in
[docs/methodology.md](docs/methodology.md) and [docs/findings.md](docs/findings.md).

The system I tested it on went from **0.376 to 0.782 recall@1**.

## The measurement problem, in nine parts

Each one is a general technique, what it looks like here, and what it caught. Full
version in [docs/methodology.md](docs/methodology.md).

| | technique | what it caught |
|---|---|---|
| 1 | Get labels from outside the system you are testing. Mine come from a second dataset, located in the corpus by substring search (512 articles, 92.6%) | this project compares two chunkers. A label from either one decides the comparison before you run it |
| 2 | Make the target independent of what you are comparing. Four probe keys sampled through each article, not the opening line | an opening-line test rewards whichever chunker happens to start chunks where articles start |
| 3 | Filter leakage when an LLM drafts your questions. Reject on shared word runs and token overlap, then check the question still matches its article | 1 of 34 drafts rejected, 8 of 164 dropped for drift. Median overlap 0.26, which I publish because it is the main reason to doubt the set |
| 4 | Fingerprint the ground truth so a run records what "correct" meant, and refuse to compare across definitions | two of my eval sets share every question id and differ only in gold. Nothing else separates them |
| 5 | Verify your negatives instead of trusting them | 6 of 40 rejected because the corpus can actually answer them. 2 of the original 8 were just wrong |
| 6 | Look for the confound your metric is hiding. recall@k quietly favours bigger chunks, so measure at a fixed token budget | answer reached in 278 tokens vs 1,450. 91.4% vs 47.7% inside a 1,024-token budget |
| 7 | Say what you cannot measure. MDE is ~9.9 pp at n=197 and gets printed on every report | a +21.2 pp result reported as "effect size uncertain", because the interval touched zero |
| 8 | Separate a regression from no effect. Four verdicts, not two | five of six metrics in one comparison were significant regressions labelled "not established" |
| 9 | Notice when the domain changes what correct means. This one needs reading the data | 8 of 16 gold labels pointed at repealed law. The metric was rewarding citing text that no longer applies |

## The system I tested it on

A retrieval pipeline over 2,434 Egyptian legal documents, statutes and Court of
Cassation rulings, 42,502 chunks. It all runs locally. No paid APIs, a 6GB laptop GPU,
$0 of inference spend.

```
query -> route -> BM25 + dense -> RRF -> cross-encoder -> ranking priors -> confidence gate -> grounded answer
```

197 answerable questions across 8 legal domains, with paired bootstrap CIs on
everything:

| metric | baseline | shipped | delta | 95% CI |
|---|---|---|---|---|
| recall@1 | 0.376 | **0.782** | +40.6 pp | [+32.0, +49.2] p<0.001 |
| recall@5 | 0.655 | **0.919** | +26.4 pp | [+19.8, +33.0] p<0.001 |
| MRR@10 | 0.494 | **0.838** | +34.4 pp | [+27.8, +41.2] p<0.001 |
| article coverage@10 | 0.703 | **0.911** | +20.8 pp | [+15.0, +26.6] p<0.001 |
| mean tokens to reach the answer | 1,450 | **278** | -81% | |

The baseline is 512-token fixed windows with dense retrieval only, which is what every
tutorial ships.

I picked every design decision using criminal law questions, because that is all the
seed dataset covered. The other seven domains are effectively held out:

| domain | n | recall@1 | recall@5 |
|---|---|---|---|
| rent | 22 | 0.955 | 0.955 |
| civil procedure | 25 | 0.880 | 0.920 |
| criminal law (tuned on) | 33 | 0.879 | 0.939 |
| civil | 25 | 0.840 | 1.000 |
| commercial | 24 | 0.708 | 0.958 |
| personal status | 19 | 0.684 | 0.789 |
| evidence | 24 | 0.667 | 0.833 |
| labor | 25 | 0.600 | 0.920 |

Criminal law is not the best domain, so I did not overfit to it. recall@5 stays between
0.789 and 1.000 everywhere, which means the weak domains have a ranking problem, not a
retrieval problem. The answer is in the candidate set, just not first.

### What each part contributed

| configuration | recall@1 | median query |
|---|---|---|
| `baseline`, fixed chunks, dense only | 0.376 | 0.20s |
| `ablation_bm25_only`, article chunks, BM25 only | 0.391 | **0.007s** |
| `ablation_article_chunk_only`, article chunks, dense | 0.452 | 0.17s |
| `ablation_article_hybrid_norerank`, plus BM25 and RRF | 0.487 | 0.18s |
| `improved`, plus `bge-reranker-v2-m3` reordering | 0.736 | 4.22s |
| **`improved_priors`** (shipped), plus deterministic priors | **0.782** | 4.68s |

One result I did not expect: **BM25 alone on article chunks gets 0.391 recall@1 in 7ms
per query.** Half the final accuracy at 1/600th of the cost. Legal queries are full of
exact tokens, so lexical search is strong on them. Any claim that dense retrieval is
necessary here has to beat that first.

The one genuinely domain-specific piece of engineering is the segmenter. The corpus has
**zero newline characters**. All 2,434 documents are single unbroken runs of text,
15,116 characters on average. And `مادة` means two different things: "Article 2:" as a
heading, and "article 549 of" as a citation. There are 8,409 definite against 11,201
bare occurrences. If you split on the wrong one you cut a court ruling in half exactly
where it quotes a statute.

Two signals separate them. Lexical context, and the fact that real headings count
upward (98% monotonic against 50% for citations). After that, **92.4% of chunks carry a
usable citation, against 0% for fixed windows.** More in
[docs/how-it-works.md](docs/how-it-works.md).

### Where it is weak

Answer generation, not retrieval. Faithfulness is **0.845** and only **56% of answers
are fully grounded**, so roughly one claim in six is not supported by the text the model
was given. The judge measuring that is the same model family that writes the answers. I
validated it against corruptions where I knew the answer, and it catches only **50% of
altered numbers**, which in legal text are sentence lengths, fines and deadlines. Trust
the citations over the wording.

I am stating this plainly because it is the honest read of the project. The measurement
discipline improved the component I pointed it at, and the weakest link is one I pointed
it at once.

## Try it

One HTTP service. FastAPI, and it streams the citations before the prose, because the
citations are the part worth trusting.

```bash
docker compose up --build
```

Or against a local checkout with the indexes already built:

```bash
uvicorn arabic_legal_rag.api.app:app --port 8000
```

Then open `http://localhost:8000`. `/readyz` stays false for about 45 seconds while the
models load. The page ships four example questions, and
`scripts/27_verify_demo_examples.py` checks each one still clears the confidence gate.

Ask it `ما هي عقوبة السرقة بالإكراه؟` (penalty for robbery with force) and it returns
Penal Code **article 314** at rank 1, with rerank `+4.97`, dense `0.700` and BM25
`22.28` all shown in the UI. Rank 2 is the same article 314 from a superseded edition.
The current text says `السجن المشدد`, the repealed one says `الأشغال الشاقة`. That is
the edition problem from part 9, visible in one screen.

| what you see | median |
|---|---|
| the 5 cited articles | 6.6s |
| first words of the answer | 13.1s |
| complete answer | 28.2s |

## Running it

You need [Ollama](https://ollama.com) and Python 3.10+.

```bash
pip install -e ".[dev]"
```

```bash
pytest -q
```

331 tests, and they need no GPU, no network and no corpus. Building the pipeline from
scratch takes about 2 hours on a GTX 1660 Ti, nearly all of it indexing:

```bash
python scripts/01_ingest.py && python scripts/02_chunk.py --strategy both && python scripts/03_index.py --strategy both
```

Setup, the HTTP API and the latency breakdown are in
[docs/deployment.md](docs/deployment.md).

## Repository layout

```
src/arabic_legal_rag/
  config.py          frozen experiment configs, saved into every result file
  arabic.py          two-tier normalisation, light for the embedder, aggressive for BM25
  chunking/
    segment.py       heading vs citation, the core domain decision
    article.py       structure-aware chunker
    fixed.py         fixed-window baseline
  indexing/
    sparse.py        precomputed BM25 weight matrix, not rank_bm25
    dense.py         FAISS exact inner product
  editions.py        amended edition families, and which text is in force
  retrieval/
    fusion.py        reciprocal rank fusion
    priors.py        deterministic ranking priors, built from the failure analysis
  agent/
    nodes.py         route / retrieve / gate / generate as plain functions
    guardrail.py     confidence gate and threshold calibration
  api/               FastAPI service, SSE streaming, health and readiness split
  evaluation/
    seed.py          externally anchored ground truth       (parts 1 and 2)
    metrics.py       recall, MRR, nDCG, coverage, budget-matched recall   (part 6)
    significance.py  bootstrap CIs, paired tests, four verdicts   (parts 7 and 8)
    runner.py        ground-truth fingerprinting             (part 4)
    judge.py         faithfulness, and validation of the judge itself
scripts/             01 to 27, the pipeline and every experiment, in order
tests/               331 tests, no GPU or network needed
reports/             generated markdown, regenerate rather than editing by hand
results/             raw JSON per run, config and ground-truth fingerprint included
```

### Documentation

| | |
|---|---|
| [docs/methodology.md](docs/methodology.md) | start here. Building an eval set when no benchmark exists |
| [docs/findings.md](docs/findings.md) | results that contradicted something I had already concluded |
| [docs/how-it-works.md](docs/how-it-works.md) | the system, stage by stage |
| [docs/deployment.md](docs/deployment.md) | setup, HTTP API, Docker, latency |
| [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) | the whole project in order, in plain language |

## Data and models

| | source | licence |
|---|---|---|
| corpus | [`dataflare/egypt-legal-corpus`](https://huggingface.co/datasets/dataflare/egypt-legal-corpus) | MIT |
| eval seed | [`fr3on/eg-legal-instruction-following`](https://huggingface.co/datasets/fr3on/eg-legal-instruction-following) | Apache 2.0 |
| embeddings | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | MIT |
| cross-encoder | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | MIT |
| generation and judge | `qwen2.5:7b-instruct-q4_K_M` via Ollama | Apache 2.0 |

Tested and rejected, with the measurements:
[`GATE-AraBert-v1`](https://huggingface.co/Omartificial-Intelligence-Space/GATE-AraBert-v1)
as the embedder (significantly worse on 3 of 6 metrics),
[`Namaa-ARA-Reranker-V1`](https://huggingface.co/NAMAA-Space/Namaa-ARA-Reranker-V1)
(-8.6 pp), [`bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base), and
[`Mizan-Rerank-v1`](https://huggingface.co/ALJIACHI/Mizan-Rerank-v1), which was worse
than using no reranker at all.

**This is not legal advice.** It is a retrieval system over a public corpus of Egyptian
legal texts. MIT licensed, see [LICENSE](LICENSE).
