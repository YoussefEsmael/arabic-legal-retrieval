# How it works

The pipeline stage by stage, with the reason each stage exists. Every number here is
reproducible from `results/` and `reports/`.

```
query -> route -> retrieve (BM25 + dense -> RRF) -> rerank -> priors -> gate -> generate
```

## 1. Chunking on article boundaries instead of fixed windows

Two facts about the corpus decided this
([`reports/data_profile.md`](../reports/data_profile.md)).

**There are zero newline characters.** All 2,434 documents, averaging 15,116 characters,
are single unbroken runs of text. Nothing can be segmented by layout, so all structure has
to be recovered from inline Arabic markers.

**It is two genres in one dataset.** 6.6% are codified statutes organised into numbered
articles (`مادة N`), and 86.4% are Court of Cassation rulings organised by appeal
(`الطعن رقم N لسنة Y`). They need different segmentation rules.

### The trap

`مادة` does two jobs in legal Arabic:

```
heading:    ... وأحكام القانون . [ مادة 2 ] يعد محاميا من يقيد بجداول المحامين ...
reference:  ... وجوب أن يتنازل كل من الطرفين ... فى معنى المادة 549 من القانون المدنى
```

Split on the second form and you cut a court ruling in half exactly where it cites a
statute. This is not an edge case. In a sample of 800 documents there were 8,409 definite
(`المادة`) against 11,201 bare (`مادة`) occurrences.

### How I separate them

Two independent signals, combined in
[`chunking/segment.py`](../src/arabic_legal_rag/chunking/segment.py).

1. **Lexical.** Headings are bare, they follow a sentence boundary or a bracket, and the
   article body comes next. References are definite, they follow prepositions (`فى`,
   `نص`, `لأحكام`), and they are followed by `من` naming another law. `من` is the single
   most common continuation of `المادة N`, at 3,298 occurrences.
2. **Sequential.** Real headings are numbered consecutively. Over 800 documents, bare
   `مادة` sequences increase monotonically **98%** of the time. `المادة` sequences only
   **50%** of the time, which is indistinguishable from citations in arbitrary order.

Sequence validation tolerates resets, because several documents concatenate multiple laws
and the numbering restarts at 1. A reset is only accepted when the next article continues
tightly from it.

### What it produces

| | fixed (baseline) | article (shipped) |
|---|---|---|
| chunks | 25,189 | 42,584 |
| median tokens | 512 | 201 |
| **carries a usable citation** | **0%** | **92.4%** |
| embed time (GTX 1660 Ti) | 3,900s | 3,528s |

A chunk that cannot name its own source cannot be cited in an answer and cannot be checked
by a reader. That row is the practical difference between the two strategies.

Note that the article index embeds **faster despite having 1.7x more chunks**, because the
chunks are shorter and batching is length-sorted. Structure-aware chunking is cheaper to
index, not more expensive.

> After index hygiene (`scripts/17_clean_index.py` removes 80 foreign-law chunks, cleans
> 93 with navigation debris, and drops 2 emptied ones) the shipped index holds **42,502**
> chunks. Reports written before hygiene say 42,584. Both are correct at their point in
> the pipeline.

### Sub-law provenance

`law_name + article_no` is not a unique key. `doc_00000` (`قوانين الأحوال الشخصية`) is not
one law but a **compilation of 18 separately-numbered statutes**, each restarting at
`مادة 1`.

Boundaries come from the numbering restarts the chunker already validates. The enacting
formula (`قانون رقم N لسنة Y`) is then looked up backwards from each boundary purely to
label it. Searching for that formula to find boundaries fails badly, because it appears
constantly as a cross-reference inside article bodies. It is the same heading-versus-
citation trap as `مادة`. 18 of 18 spans in `doc_00000` got named this way.

Measured over the 12,417 distinct statute provisions in the index, asking how often one
citation names more than one of them:

| | before | after |
|---|---|---|
| ambiguous **within one document** | 19.00% | **0.00%** |
| chunks carrying sub-law provenance | 0 | 9,716 |

Sub-law provenance fully resolves the collision it was built for. Ambiguity across
documents remains, and that is a different problem, since those are amended editions of
the same law and are handled by
[`editions.py`](../src/arabic_legal_rag/editions.py) rather than by the citation key.

> To reproduce both rows: group `data/processed/chunks_article_640_120.jsonl` by
> `(doc_id, article_label)` with and without `sub_law`, then count the keys that map to
> more than one provision.

## 2. Hybrid retrieval, because legal queries are half lexical

**BM25 is a precomputed sparse weight matrix, not `rank_bm25`.** The BM25 weight of a term
in a document depends only on the corpus and never on the query, so it gets computed once
at build time and stored as a `scipy` CSC matrix. Scoring a query becomes summing a few
columns, which is sub-millisecond, against O(n_docs) interpreted work per query term
across 42k chunks. Vocabulary is 25,656 lemmas and the index builds in 23s.

**Dense** is `bge-m3` (1024-d) over FAISS exact inner product.

**Fusion** is reciprocal rank fusion. It works on ranks, so the two arms' incomparable
score scales never have to be normalised against each other.

Both arms earn their place. Hybrid without a reranker gets 0.487 recall@1 against dense
alone at 0.452, and BM25 alone reaches 0.391 **in 7ms per query**.

### Arabic normalisation is two-tier

Light normalisation (Unicode NFKC, tatweel, diacritics) goes on text that humans and the
embedder see. It preserves hamza and taa marbuta, because `bge-m3` was trained on natural
orthography. Aggressive normalisation (alef, yaa and taa-marbuta folding, Arabic-Indic
digits to ASCII) is applied only to BM25 keys. Without the digit fold a query for
`المادة 25` cannot match a document that wrote `المادة ٢٥`.

### Lemmatisation, measured against a hand-written stemmer

BM25 alone, identical chunks, on the 398-question slice
([`reports/morphology_ablation.md`](../reports/morphology_ablation.md)):

| mode | recall@1 | MRR@10 | vocabulary | ms/query |
|---|---|---|---|---|
| `none`, normalisation only | 0.259 | 0.326 | 83,000 | 4.4 |
| `prefix`, the incumbent | 0.334 | 0.390 | 52,530 | 4.2 |
| `root`, prefix plus suffixes | 0.342 | 0.401 | 41,867 | 4.2 |
| **`lemma`**, CAMeL Tools | **0.472** | **0.506** | 25,656 | **2.9** |

That is 13.8 pp over the incumbent (95% CI [+10.6, +17.3]) and about 30% faster, because
collapsing 83k surface forms to 26k lemmas leaves fewer columns to sum.

**CAMeL Tools runs in a quarantined environment.** It pins `numpy<2` and
`transformers==4.43.4`, and installing it next to `torch 2.6.0+cu124` would downgrade
numpy and break FAISS, `bge-m3` and the reranker. So it lives in a separate conda env,
runs once offline over the corpus vocabulary, and its output crosses the boundary as a
1.9 MB JSON map (66,991 entries, 88.7% coverage). The pipeline gets lemmatisation with
zero runtime dependency on CAMeL. A test pins the duplicated normalisation on both sides of
that boundary.

## 3. Reranking

`BAAI/bge-reranker-v2-m3` re-scores the top 30 candidates, or 15 in the demo config. It is
the single largest contributor at **24.9 pp recall@1** over RRF ordering alone, and the
most expensive at 4.2s against 0.18s per query.

Its logit is also the only score in the pipeline with an absolute, thresholdable meaning,
which is what the confidence gate runs on. RRF scores come from ranks and are nearly
constant whether or not anything relevant was found.

How I chose this model, including the two wrong answers along the way, is in
[findings.md](findings.md#choosing-the-cross-encoder).

## 4. Deterministic ranking priors

With the reranker at 0.736 recall@1 and 0.924 recall@5, **19 pp of answers were already
being retrieved and just ordered wrong**. That is a ranking problem, so I classified the
questions with gold at ranks 2 to 5 by what outranked them
([`reports/failure_analysis_pre_priors.md`](../reports/failure_analysis_pre_priors.md)):

| what beat gold at rank 1 | n | share |
|---|---|---|
| the same law, a wrong (usually adjacent) article | 15 | 40.5% |
| a different law, often sharing the article number | 9 | 24.3% |
| a court ruling or preamble, not a statute article | 8 | 21.6% |
| the same article, a different edition | 5 | 13.5% |

The clearest case is a query for **الإجراءات الجنائية م71** getting outranked by the
**Constitution's article 71**. The cross-encoder already sees `[law name, article N]`
prepended to every candidate, so it has the information and does not reliably use it.

Three cheap, auditable, GPU-free signals
([`retrieval/priors.py`](../src/arabic_legal_rag/retrieval/priors.py)):

| prior | targets | how it works |
|---|---|---|
| `citation_match` | cross-law collisions | +1 if the query names this chunk's law, +1 more if it names this chunk's article number. Scored separately, so a number match on the wrong law only gets partial credit |
| `article_kind` | rulings displacing statutes | small boost for `segment_kind == "article"`, since 181 of 197 gold are statute articles |
| `edition_currency` | superseded editions | boosts the edition in force, penalises a known-superseded one, and stays **inert where the corpus gives no evidence** |

**Result: +4.6 pp recall@1** (0.736 to 0.782), 95% CI [+1.0, +8.1], p=0.006, and +2.5 pp
MRR@10 (p=0.004). Near-misses fell from 37 to 27 and the ruling bucket halved from 8 to 4.
Citation of the edition actually in force went from **7/16 to 14/16**
([`reports/edition_currency.md`](../reports/edition_currency.md)).

Two design constraints worth stating:

- The adjusted score is used **only for ordering**. The value reported downstream stays
  the raw cross-encoder logit, because the guardrail threshold is calibrated against raw
  logits. Reporting the adjusted one would silently invalidate the gate every time a prior
  fired.
- The four weights were **set by judgement, not tuned**. Fitting them against the same 197
  questions I report the result on would be circular, and at an MDE of about 9.9 pp it
  would produce a number I could not defend.

## 5. The confidence gate

```
+------------------+   max logit < -0.417   +----------+
| Confidence Gate  |----------------------->|  Refuse  |  fixed string, no LLM
+------------------+                        +----------+
```

`scripts/06_calibrate_gate.py` sweeps thresholds over the eval set's answerable and
out-of-scope questions and maximises Youden's J subject to a sensitivity floor. Without
the floor the sweep gets perfect specificity by refusing everything.

At threshold **-0.417**, over **197 answerable and 42 out-of-scope** questions, it gets
**95.4% sensitivity and 100% specificity**
([`reports/guardrail.md`](../reports/guardrail.md)).

| class | n | min | median | max |
|---|---|---|---|---|
| answerable | 197 | -1.98 | +3.37 | +8.64 |
| out of scope | 42 | -8.39 | -4.22 | -0.61 |

The classes overlap, so perfect separation is genuinely unavailable and the sweep buys
specificity with sensitivity. Refusing 4.6% of answerable questions to stop answering 38%
of out-of-scope ones is the right trade here. A refusal costs the user one retry. A
confident answer to an unanswerable question costs them the assumption that the tool knows
when it does not know.

How the earlier "100% / 100%" turned out to be 61.9% specificity is in
[findings.md](findings.md#the-guardrail-was-619-specific-not-100).

**The refusal path makes no LLM call.** Letting the model phrase its own refusal invites it
to be helpful and slip in a remembered fact about Egyptian law, which is exactly the
hallucination the gate just fired to prevent. A fixed string cannot do that.

**The threshold belongs to a specific model pair.** `GuardrailConfig.calibrated_for` is a
hard-coded recorded fact (`"BAAI/bge-m3|BAAI/bge-reranker-v2-m3"`), not derived from the
current model constants, and `06_calibrate_gate.py` refuses to reuse a threshold whose
provenance does not match. It was briefly written as an f-string over the live constants,
which silently followed whatever model was configured and made the staleness check always
pass.

## 6. The agent

Composed with LangGraph ([`agent/graph.py`](../src/arabic_legal_rag/agent/graph.py)), but
each node is a plain function in
[`agent/nodes.py`](../src/arabic_legal_rag/agent/nodes.py). Routing, the gate and grounded
generation are all testable without standing up a graph runtime, and there is no second
implementation to drift out of sync.

A router (Qwen2.5) sends greetings and meta-questions to a direct-answer path, so retrieval
only runs on legal questions. Every run returns a full trace of which branch was taken,
what was retrieved and what the gate scored. For a legal system the question an auditor
asks is never "what did it say" but "on what basis".

Generation and judging both use `qwen2.5:7b-instruct-q4_K_M` via Ollama. The demo serves
`qwen2.5:3b`. Retrieval is identical, only answer fluency differs.
