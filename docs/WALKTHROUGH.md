# Walkthrough — the project in order, in plain language

This is the file to read before talking about the project. It is written to be
*explainable*, not exhaustive. Everything here is backed by something in `reports/`
or `results/` if someone wants to dig.

---

## The 30-second version

> I built a retrieval system over 2,434 Egyptian legal documents — statutes and court
> rulings — that finds the article answering a legal question and cites it. The
> interesting part isn't the RAG pipeline, it's the measurement: I took rank-1
> accuracy from 0.38 to 0.78 by testing each change rather than assuming it helped,
> and four of the changes I built turned out to make things worse, so I didn't ship
> them. It all runs locally on a 6GB laptop GPU with no paid APIs.

If they want one more sentence, use this one:

> The result I'd actually highlight is a negative one: my safety guardrail reported
> 100% specificity, and when I wrote harder test cases it turned out to be 61.9%.

---

## The problem, plainly

Someone asks a question about Egyptian law in Arabic. The system has to find the
specific article that answers it, out of ~42,000 chunks of text, and cite it — so a
lawyer can check the source rather than trust the model's prose.

Three things make this harder than generic RAG:

1. **The corpus has no structure to parse.** Every document is one unbroken run of
   text — no newlines at all. Article boundaries have to be recovered from the Arabic
   itself.
2. **Arabic is morphologically rich**, so lexical search needs real linguistic
   handling, not just lowercasing.
3. **Being wrong is expensive.** Citing a repealed article is worse than saying "I
   don't know". So the system needs to know when it doesn't know.

---

## What I did, in order

### Round 1 — Get a baseline and something to measure against

Built the obvious pipeline first: 512-token fixed windows, dense embeddings only. It
scored **0.376 recall@1**. That is the number every tutorial ships, and it's the
number everything else is measured against.

Then I built the evaluation set, which took longer than the pipeline. The key rule:
**ground truth comes from upstream data, never from my own output.** A separate
Hugging Face dataset supplies verbatim article text; I locate that text inside the
corpus by substring search (512 articles anchored, 92.6% success) and mark the located
span as gold. If I had labelled gold using my own chunker, a bad chunk boundary would
have moved the prediction *and* the target, and the score would have meant nothing.

> **Interview line:** "The first thing I built was the thing that could tell me I was
> wrong."

### Round 2 — Chunking

Read the corpus and found two facts that shaped everything: zero newlines, and two
completely different genres (6.6% statutes, 86.4% court rulings) mixed in one dataset.

The hard part is that `مادة` means both "Article 2:" as a heading and "article 549 of
the Civil Code" as a citation. Splitting on the second form cuts a ruling in half
exactly where it quotes a law. I separated them with two independent signals: lexical
context (headings are bare and followed by the article body; citations are definite
and followed by `من` naming another law), and sequence (real headings count upward —
98% monotonic, vs 50% for citations).

Result: **+7.6 pp recall@1**, and more importantly **92.4% of chunks can name their
own source** versus 0% for fixed windows. A chunk that can't cite itself is useless in
a legal answer.

> **Interview line:** "Fixed-size chunking produced chunks that started mid-sentence
> and ended mid-word. You can't cite one of those."

### Round 3 — Hybrid retrieval

Added BM25 alongside the dense index and fused with reciprocal rank fusion. Worth
+3.5 pp on top of article chunking.

The result I actually found interesting: **BM25 alone gets 0.391 recall@1 in 7
milliseconds** — half the final system's accuracy at 1/600th of the cost. Legal
queries are full of exact tokens: article numbers, law numbers, years. That's a
baseline any fancy approach has to beat before it's worth the latency.

I also implemented BM25 as a precomputed sparse matrix rather than using a library.
The BM25 weight of a term in a document depends only on the corpus, never the query,
so it's computed once at build time; scoring becomes summing a few columns of a scipy
matrix. Sub-millisecond instead of iterating 42k chunks in Python.

### Round 4 — The reranker, and two wrong answers

This is the biggest single win (+24.9 pp) and the part where I made the most
mistakes.

**Mistake one:** I tested a promising Arabic reranker on four hand-picked examples. It
looked spectacular. At n=398 it was the *worst* of four models — worse than using no
reranker at all. Four examples is noise, and it feels exactly like signal.

**Mistake two:** I concluded "the Arabic-native reranker beats the general one" and
wrote it in a code comment. It sat there for weeks. The "general one" I'd compared
against was `bge-reranker-base` — the weak v1. When I finally ran `bge-reranker-v2-m3`,
the multilingual model beat the Arabic fine-tune by **8.6 pp**.

The same thing happened on the embedding side: an Arabic-native encoder lost to
`bge-m3` on 3 of 6 metrics. Two Arabic-specialised models, both beaten by the
multilingual bases they were fine-tuned from.

> **Interview line:** "The lesson was that language coverage wasn't the binding
> constraint — retrieval-objective training was. A model trained on query–passage
> relevance transfers to Arabic legal text better than an Arabic model trained on
> sentence similarity."

Also worth knowing: at one point I measured that "reranking hurts" — it cost 15 pp.
That was true of *that model*, not of reranking. Swapping the model reversed the sign
completely. Component conclusions drawn on one model instance don't transfer.

### Round 5 — Ranking priors

At this point recall@5 was 0.924 but recall@1 was 0.736. That gap means the answer was
*already retrieved* and just ordered wrong — a ranking problem, not a retrieval one.

So I classified every near-miss by **what beat the right answer**:

| what outranked gold | share |
|---|---|
| the same law, a wrong (usually adjacent) article | 40.5% |
| a different law, often sharing the article number | 24.3% |
| a court ruling instead of a statute | 21.6% |
| the same article, a superseded edition | 13.5% |

The clearest case: a query for *Criminal Procedure article 71* was outranked by the
*Constitution's* article 71.

Three of those four buckets have cheap deterministic fixes — does the query name this
chunk's law? is this a statute or a ruling? is this edition still in force? No GPU, no
model, fully auditable. **+4.6 pp recall@1** (p=0.006).

> **Interview line:** "I didn't add a technique because it was fashionable. I looked
> at what was actually beating the right answer and wrote three rules against it."

Two things I'd want to say about the design if pushed: the priors only affect
*ordering*, never the score reported downstream, because the confidence gate is
calibrated on raw cross-encoder logits and reporting an adjusted score would silently
invalidate it. And I set the weights by judgement rather than tuning them, because
fitting them on the same 197 questions I report the result on would be circular.

### Round 6 — Editions, and the eval set that was rewarding repealed law

I noticed major statutes appear multiple times in the corpus and assumed redundancy —
I was going to deduplicate them. That was wrong, and it took domain knowledge to
correct: **Egyptian laws recur as successive amended editions.** Same law, new
provisions. One of them is in force; the others are repealed.

Two problems fell out of this:

1. **Deduplication was dropping amended law.** It keyed on a 300-character prefix, and
   an amended article opens identically and appends provisions — so it looked like a
   duplicate — hundreds of chunks in the index are distinct texts sharing an
   opening.
2. **My eval set had no edition policy.** Gold pointed at whichever copy the question
   author happened to anchor on. In the one family with explicit amendment markers,
   **8 of 16 gold labels pointed at the repealed text** — so the metric was rewarding
   citing law that no longer applies.

I built a corrected eval set alongside the original (never overwriting it), and report
two metrics separately that never get merged: *rule recall* — did you find the right
provision, in any edition? — and *edition currency* — did you cite the one still in
force?

> **Interview line:** "This is the part I couldn't have done without reading the
> actual documents. It looked like a data quality problem and it was a legal one."

### Round 7 — The guardrail, and the number I had to retract

The system refuses to answer when it isn't confident. The threshold is calibrated, not
guessed: sweep it over answerable and out-of-scope questions and maximise Youden's J,
subject to a sensitivity floor — without the floor, the sweep gets perfect specificity
by refusing everything.

It reported **100% sensitivity and 100% specificity**. I published that.

Then I noticed it was resting on **8** hand-written out-of-scope questions, so I wrote
40 harder ones — foreign jurisdictions, invented statutes, requests for advice rather
than text, questions about the assistant itself. Crucially I **verified** them rather
than trusting my own labels: each candidate was retrieved for and kept only if the
corpus genuinely couldn't answer it. Six were rejected because the corpus *could*.

Against 42 negatives instead of 8, the published threshold's specificity was
**61.9%** — 16 of 42 out-of-scope questions would have been answered confidently. The
easy negatives topped out at −3.97, implying a wide margin. The real ceiling was −0.61,
which sits *above* the answerable minimum of −1.98. The classes overlap; perfect
separation was never available.

Recalibrated: **95.4% sensitivity, 100% specificity** at threshold −0.417.

> **Interview line:** "A guardrail's headline number describes the difficulty of its
> test until proven otherwise. A sample too small to contain your failure cases will
> always report that you have none."

This was the third time the same metric corrected downward as the test got harder —
33 questions said 100%, 197 said 95%, and real negatives exposed the specificity half.

### Round 8 — Things I built and threw away

Four ideas, all reasonable, all measured, all rejected:

- **Contextual chunk enrichment** (prepend genre/subject before embedding) — two GPU
  hours to re-embed 42,502 chunks. Not established on any of six metrics. In
  hindsight predictable: 66% of chunks have no subject label, so the prefix was mostly
  fixed boilerplate diluting short articles.
- **HyDE** — significantly *worse* on 4 of 6 metrics. It helps on vague questions;
  this corpus's hard cases are precise citation lookups where an invented answer just
  adds noise.
- **Multi-query expansion** — significantly worse on recall@1.
- **An Arabic-native embedder** — significantly worse on 3 of 6 metrics.

> **Interview line:** "About half the things I tried didn't work. The value of the
> harness was that it took an afternoon to find that out instead of shipping them."

---

## Numbers to know cold

| | |
|---|---|
| corpus | 2,434 documents, ~25M tokens, 1,997 distinct law names |
| chunks | 42,502 (article strategy) vs 25,189 (fixed baseline) |
| eval set | 197 answerable questions, 8 domains, + 42 out-of-scope |
| recall@1 | 0.376 → **0.782** |
| recall@5 | 0.655 → 0.919 |
| minimum detectable effect | ~9.9 pp at n=197 |
| biggest single win | cross-encoder reranking, +24.9 pp |
| cheapest useful thing | BM25 alone, 0.391 recall@1 in 7 ms |
| guardrail | 95.4% sensitivity / 100% specificity, 42 negatives |
| faithfulness | 0.845 mean, 56% fully grounded |
| latency | 6.6s to citations, 13.1s to first word, 28.2s complete (GPU, 3B generator) |
| tests | 331, no GPU or network |

---

## Questions to expect, and honest answers

**"Why not just use LangChain / LlamaIndex?"**
I use LangGraph for the agent composition, but every node is a plain function that's
testable without a graph runtime. The parts that determine quality — chunking,
retrieval, ranking — are mine, because the whole point was to measure and change them.
A framework that hides those decisions would have hidden the ones that mattered.

**"How do you know your eval set isn't leaking?"**
Two ways. The gold labels come from a separate dataset, located in the corpus by
substring match — never from my own chunker. And the LLM-drafted questions are scored
for lexical overlap with their source article, with over-threshold drafts rejected;
median overlap among accepted questions is 0.26. I report that number because it's the
main reason to distrust the set.

**"Is 0.782 good?"**
Against the baseline everyone ships, yes — it's more than double. Against a production
legal tool, no. And I'd flag that the eval set covers 19 laws out of 1,997, so it
tells you the pipeline works on the domains it was tested on, not that it works on
Egyptian law.

**"What's the weakest part?"**
Answer generation, not retrieval. Faithfulness is 0.845 and only 56% of answers are
fully grounded — about one claim in six isn't supported by the text the model was
given. And the judge measuring that is the same 7B model that writes the answers; I
validated it against known corruptions and it catches only 50% of altered numbers,
which in legal text are exactly the things that matter — sentence lengths, fines,
deadlines.

**"What would you do next?"**
Three things in order. First, expand the eval set — at ~10 pp detection I can't measure
the 3–5 pp improvements that are left, so that's the actual bottleneck, not the
retriever. Second, adjacent-article discrimination: 40% of remaining failures are the
right law and the wrong neighbouring article, and nothing in the pipeline targets it.
Third, answer-level quality, since that's now the weak link.

**"What went wrong?"**
Pick one and be specific — the guardrail (§Round 7) is the best one, because the
correction was mine, it was material, and it went the direction that made the project
look worse. The reranker chosen from four examples is the second best.

**"Why does it need a GPU?"**
Reranking 15 candidates costs 25.3s on CPU against 2.0s on GPU. I measured every
alternative: INT8 quantisation gives 1.7× but shifts scores by more than the
confidence gate's entire margin; a smaller candidate pool costs 6 pp; dropping the
cross-encoder costs 25 pp. So I stated the GPU requirement rather than shipping a demo
that takes forty seconds to answer.

---

## The one thing to lead with

If you only get to make one point about this project, make it this:

> Most of what I learned came from measurements that contradicted something I'd
> already written down — a code comment, a README claim, a linguistic argument I was
> confident in. The pipeline is fine. The harness that kept catching me is the part I'd
> build the same way again.
