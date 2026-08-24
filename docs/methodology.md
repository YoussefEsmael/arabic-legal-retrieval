# Building an evaluation set when no benchmark exists

Arabic legal retrieval has no benchmark. There is no MS MARCO, no BEIR task, no
labelled query–passage set for Egyptian law. So the first question was not "which
retriever is best" but **"by what measurement would I know?"**

Answering that took longer than building the retriever, and it is the part of this
project that transfers. What follows is organised by technique rather than by
chronology: the general problem, how it was instantiated here, and what the technique
actually caught. Several of these caught errors in my own prior conclusions — those
are noted, because a validation method that never fires is not evidence that the work
was correct.

---

## 1. Anchor ground truth outside the system under test

**The problem.** If gold labels are produced by the same component you are evaluating,
a bug moves the prediction *and* the target together, and the metric stops measuring
anything. This is most tempting exactly where it is most damaging: it is very easy to
define "the right chunk" using your own chunker.

**Instantiation.** Gold comes from a second, independent dataset.
[`fr3on/eg-legal-instruction-following`](https://huggingface.co/datasets/fr3on/eg-legal-instruction-following)
supplies, per row, an article's metadata and the **verbatim text of that article**.
That text is then located inside the retrieval corpus
([`dataflare/egypt-legal-corpus`](https://huggingface.co/datasets/dataflare/egypt-legal-corpus))
by normalised substring search. **512 of 553 articles anchored, 92.6%.**

Nothing in the label pipeline touches the chunker, the embedder or the retriever.

**Why it mattered here.** The whole project compares two chunking strategies against
each other. Any label derived from either one would have decided that comparison
before it was run.

---

## 2. Make the target invariant to the thing you are comparing

**The problem.** Even with external labels, the *matching rule* can smuggle in a
preference. "Does the retrieved chunk contain the article's opening line?" silently
rewards whichever strategy happens to start chunks where articles start — which is
precisely the strategy under evaluation.

**Instantiation.** Each gold article is reduced to four **probe keys** sampled at
intervals through its text. A retrieved chunk counts as a hit if it contains *any*
probe. A chunk covering only the middle of an article is recognised as readily as one
covering its head.

This also buys a finer metric for free: the *fraction* of an article's probes covered
becomes `article coverage@k`, which measures how much of the whole provision was
retrieved rather than whether a fragment matched. That is the metric that isolates
chunking (0.703 → 0.911).

**Transferable form.** When comparing segmentation strategies, the match predicate
must not depend on segment boundaries.

---

## 3. Control leakage when questions are model-drafted

**The problem.** Hand-writing hundreds of domain questions requires a domain expert.
The alternative — having an LLM draft questions from the passage — introduces the
classic leak: the model inherits the passage's rare vocabulary, retrieval then
succeeds by string matching, and reported recall is inflated by an amount nobody
measures.

**Instantiation.** Three layers:

1. The drafting prompt forbids quoting.
2. Every draft is scored for **lexical leakage** — longest run of shared content words,
   plus token overlap — and over-threshold drafts are rejected. Of 34 curated drafts,
   1 was rejected (6-word verbatim run, 0.72 overlap).
3. Every draft is checked for **question–article correspondence**: does this question
   specifically and unambiguously match the article it was drafted from, or is it
   equally answerable from unrelated law? 8 of the 164 domain questions were dropped
   for drifting from their source
   ([`reports/correspondence_check.md`](../reports/correspondence_check.md)).

**Median lexical overlap among accepted questions: 0.26.** That number is published
rather than buried, because it is the single strongest reason to distrust this eval
set. A reader who thinks 0.26 is too high can discount the results accordingly; they
cannot do that if the number is not there.

**What remains unfixed.** Filtering bounds the leak; it does not eliminate it, and it
does nothing about the deeper issue that the *questions* still encode a model's idea
of how a person asks. A set written by a practising lawyer would be strictly better.

---

## 4. Fingerprint the ground truth, and refuse to compare across definitions

**The problem.** Result files accumulate. Eval sets get corrected. Nothing in a
results directory records *what "correct" meant* when a run was scored, so a paired
test can silently blend two definitions of correctness and report the difference as a
retrieval effect.

**Instantiation.** Every run records a hash of its ground truth — document ids,
article numbers, probe keys — alongside its metrics. The analysis scripts refuse to
pair runs whose fingerprints differ, and refuse runs with **no** fingerprint rather
than grandfathering them.

**What it caught.** Two eval sets in this repo share identical question ids and differ
only in which edition of a statute each gold points at (§9). Every other guard — qid
overlap, question count, eval-set filename — passes for both. The fingerprint is the
only thing that separates them.

It also caught a run predating the field entirely (`improved_namaa`), which shared
qids with the current set and would otherwise have been compared against it.

**And it caught a gap in itself.** The significance script applied the check; the
failure-analysis script did not, and its cross-configuration tables had been comparing
the shipped run against that unverifiable one. Adding the check changed the numbers.
**A guard is worth the number of places that apply it** — which is an argument for one
shared helper over two scripts trusted to agree.

---

## 5. Verify negatives instead of trusting them

**The problem.** A refusal mechanism is evaluated against examples it should refuse.
Those examples are usually hand-written, and hand-written negatives fail in the
direction that flatters the system: the author writes questions they *believe* are out
of scope, without checking.

**Instantiation.** Each candidate negative is retrieved for, and kept only if its top
score falls below the 5th percentile of answerable questions. Anything above is
**rejected as a negative** — the corpus can evidently say something about it. Of 40
candidates, 34 survived; 6 were rejected, including a request for legal advice that
retrieves the statute the advice would concern.

**What it caught, twice.**

First, in the original 8 negatives: two were simply wrong. The corpus contains four
documents on French law — one titled `طلاق طبقا للقانون الفرنسى` — and three on Saudi
labour law. The gate was answering them correctly and being scored as wrong.

Second, and more seriously, the size of the negative set was itself the measurement.
At 8 negatives the gate reported **100% specificity**. Against 42, the same threshold
scores **61.9%** — 16 of 42 out-of-scope questions would have been answered
confidently. The 8 easy negatives topped out at −3.97, implying a wide margin; the real
ceiling is −0.61, which sits *above* the answerable minimum of −1.98. The classes
overlap. Perfect separation was never available.

**The general form: a sample too small to contain your failure cases will always
report that you have none.** This metric corrected downward three times — 33 questions
said 100%, 197 said 95%, 42 real negatives exposed the specificity half — every time
from making the test harder rather than the system better.

---

## 6. Find the confound your headline metric is hiding

**The problem.** `recall@k` is not neutral between systems that retrieve differently
sized units. A 512-token window is ~2.5× an article chunk, so at k=5 one system is
handed ~2,560 tokens of context and the other ~1,000. A larger net catches more fish.
That says nothing about aim, and it silently favours the baseline.

**Instantiation.** `recall@budget` fills both systems' results to an **identical token
budget** and asks which one puts the answer inside it — because what actually
constrains a deployed system is the context window, measured in tokens, not a count of
retrieved items.

| | baseline | shipped |
|---|---|---|
| mean tokens to reach the answer | 1,450 | **278** |
| answer inside a 1,024-token budget | 47.7% | **91.4%** |

**Why this belongs in a methodology doc rather than a results section.** The metric was
built specifically because quoting only `recall@k` would have been a rigged experiment
in the pipeline's own favour. Looking for the confound that flatters you is a habit,
not a one-off.

---

## 7. State what you cannot measure

**The problem.** A reported difference smaller than the resolution of the test is not a
small effect; it is no information. Most evaluation writing omits the resolution
entirely, which makes every point estimate look equally meaningful.

**Instantiation.** 10,000 bootstrap resamples, paired on question, 95% percentile
intervals. **Minimum detectable effect at n=197: ~9.9 pp**, computed and printed at the
top of every significance report.

This changed decisions rather than decorating them:

- An earlier configuration scored **+21.2 pp** and *failed* the test (p=0.040, CI
  touching zero). It was reported as "improves retrieval, effect size uncertain" — not
  as a +21 pp win.
- The eval set was deliberately expanded from 33 to 197 questions, which **dropped the
  headline** from 0.727 to 0.650 at the time while cutting the MDE from ~24 pp to
  ~9.9 pp. A lower point estimate with tight intervals beats a higher one that cannot
  be defended, and it is what later made a +8.6 pp reranker difference provable rather
  than plausible.
- The prior weights were **not tuned**, because fitting four parameters against the
  same 197 questions the result is reported on would be circular at this resolution.

**The current binding constraint is the eval set, not the retriever.** The remaining
improvements are projected at 3–5 pp, below what n=197 can resolve. Building them
before expanding the set would produce numbers that cannot be defended.

---

## 8. Distinguish a regression from no effect

**The problem.** A one-sided test for improvement returns "not significant" for a
change that made things *worse*, because a negative delta trivially fails a test for a
positive one. "Not significant" then reads as "no difference", and a harmful change
ships.

**Instantiation.** Four verdicts, not two: `significant`, `significantly worse`,
`suggestive`, `not established`.

**What it caught.** Five of six metrics in one model comparison were labelled "not
established" when they were significant *regressions*. A latency sweep reported a
−7.3 pp loss as "no detectable loss".

The same class of bug recurred in the report *prose*: the generator emitted a
hardcoded closing paragraph — "the improved pipeline wins on every metric" — into every
comparison regardless of the verdicts above it, including one where the challenger lost
significantly on four metrics. A reusable helper applied to the wrong question is its
own failure mode, and it does not stop being one because the statistics underneath are
correct.

---

## 9. When the domain redefines what "correct" means

**The problem.** Sometimes the labels are not noisy — they are answering a different
question than the one that matters. No amount of statistical care detects this; it
requires reading the data.

**Instantiation.** The corpus repeats major statutes. I first read this as redundancy
and proposed deduplicating. That was wrong: **Egyptian laws recur as successive amended
editions** — the same rule with new provisions added, one of which is in force and the
others repealed.

Two consequences:

1. **Retrieval-time deduplication was dropping amended law.** It keyed on a
   300-character prefix, and an amended article opens identically and appends
   provisions, so it read as a duplicate.
2. **The eval set was rewarding citation of repealed law.** 52 of 197 questions have
   gold inside a multi-edition law, assigned with no edition policy. In the one family
   with explicit amendment markers, **8 of 16 gold labels pointed at superseded text**.

**How it was handled.** A corrected eval set is written **alongside** the original,
never over it, so the labelling change stays a paired, reproducible comparison. Two
metrics are reported separately and never merged: *rule recall* (did it find the right
provision, in any edition?) and *edition currency* (did it cite the text still in
force?). Families where no member carries a version marker are recorded as **co-equal**
rather than ordered by guesswork.

**One trap worth recording.** Matching articles across editions cannot key on digits
alone: gold `126 مكررا` and the current edition's `126 مكرر` are the same provision
spelled differently, while plain `126` is a different law. A digits-only match would
have "fixed" the label by pointing it at the wrong article.

**The honest caveat.** The `edition_currency` ranking prior and the corrected labels
encode the **same judgement** ("prefer the text in force"), so part of that prior's
measured +4.6 pp is agreement with a policy I chose. The correction is defensible
independently — citing repealed law is wrong, and it was documented before the prior
existed — but the magnitude is labelling-dependent and should not be quoted without
this sentence attached.

---

## What the method cost, and what it caught

The harness is roughly half the code in this repo and considerably more than half the
time. What it returned:

| finding | without the harness |
|---|---|
| A cross-encoder chosen from 4 hand-picked examples was the **worst of 4** at n=398 — worse than no reranker | would have shipped a model that degrades retrieval |
| "The Arabic-native reranker wins" had only been tested against the wrong baseline; against `bge-reranker-v2-m3` it **loses by 8.6 pp** | a false claim, live in a config comment for weeks |
| An Arabic-native embedder was **significantly worse** than its multilingual base on 3 of 6 metrics | plausible-sounding choice, quietly worse |
| A stemmer defended in a code comment on linguistic grounds **lost to lemmatisation by 13.8 pp** | a correct argument producing a wrong decision |
| Contextual enrichment, HyDE and multi-query: **all rejected**, two significantly worse | three fashionable additions, shipped on vibes |
| The guardrail's 100% specificity was **61.9%** | a published safety claim that was false |
| "Reranking hurts" was true of one model, not the technique | a component-level conclusion that does not generalise |

Six of these seven are corrections to something I had already concluded and in three
cases already written down. That ratio is the argument for the method.

---

## Limitations of the method itself

Being critical about the evaluation, not just with it.

**It is substantially self-referential.** Questions drafted by Qwen2.5. Negatives
written by me and screened against my own retriever. The faithfulness judge is the same
model family as the generator. Prior weights set by my judgement. Edition policy chosen
by me. This is a large apparatus resting on one person's calls, and the calls are
correlated with each other.

**The judge is measured but weak where it matters most.** Validated against corruptions
with known labels: 100% detection on inserted negations and swapped actors, but **50%
on altered numbers** — which in legal text are sentence lengths, fines and filing
deadlines, the most consequential error class there is. Overall 75% detection, 16.7%
false-flag rate.

**Coverage is narrow.** 19 laws across 8 domains, not 1,997. Retrieval always runs
against the full 2,434-document corpus so the haystack is full-size, but the needles are
clustered.

**The rigor went where it was easiest.** Retrieval was measured to three decimals and
improved from 0.376 to 0.782. Answer faithfulness sits at 0.845 with only 56% of
answers fully grounded, was measured once, and is still listed as future work. A
methodology that reliably improves the component it enjoys measuring is not yet a
methodology for improving systems.
