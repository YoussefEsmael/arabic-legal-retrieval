# Building an eval set when there is no benchmark

Arabic legal retrieval has no benchmark. There is no MS MARCO, no BEIR task, no
labelled query and passage set for Egyptian law. So my first question was not "which
retriever is best". It was "how would I know?"

Answering that took longer than building the retriever, and it is the part of this
project that transfers to a different problem. I have organised it by technique rather
than by what I did first, so each part is: the general problem, what it looks like
here, and what it actually caught.

Several of these caught mistakes in conclusions I had already reached. I have said so
in each case, because a check that never fires is not evidence that the work was
right.

## 1. Get your labels from outside the system you are testing

**The problem.** If the labels come from the same component you are evaluating, a bug
moves the prediction and the target together and the metric stops meaning anything.
This is most tempting exactly where it does the most damage. It is very easy to define
"the right chunk" using your own chunker.

**What I did.** Labels come from a second dataset.
[`fr3on/eg-legal-instruction-following`](https://huggingface.co/datasets/fr3on/eg-legal-instruction-following)
gives, per row, an article's metadata and the verbatim text of that article. I then
locate that text inside the retrieval corpus
([`dataflare/egypt-legal-corpus`](https://huggingface.co/datasets/dataflare/egypt-legal-corpus))
by normalised substring search. **512 of 553 articles anchored, 92.6%.**

Nothing in the label pipeline touches the chunker, the embedder or the retriever.

**Why it mattered here.** The main comparison in this project is between two chunking
strategies. Any label built from either one would have settled that comparison before I
ran it.

## 2. Make the target independent of the thing you are comparing

**The problem.** Even with external labels, the matching rule can smuggle in a
preference. "Does the retrieved chunk contain the article's opening line" quietly
rewards whichever strategy starts chunks where articles start, and that strategy is
exactly what is being evaluated.

**What I did.** Each gold article is reduced to four probe keys sampled at intervals
through its text. A retrieved chunk counts as a hit if it contains any probe. A chunk
covering only the middle of an article counts the same as one covering the start.

This gives a second metric for free. The fraction of an article's probes covered
becomes `article coverage@k`, which measures how much of the whole provision came back
rather than whether some fragment matched. That is the metric that isolates chunking
(0.703 to 0.911).

**The general form.** If you are comparing segmentation strategies, your match rule
cannot depend on segment boundaries.

## 3. Filter leakage when an LLM drafts your questions

**The problem.** Hand-writing hundreds of domain questions needs a domain expert. The
alternative is having a model draft questions from the passage, and that leaks: the
model picks up the passage's rare vocabulary, retrieval then succeeds by string
matching, and the recall you report is inflated by an amount nobody measures.

**What I did.** Three layers.

1. The drafting prompt forbids quoting.
2. Every draft is scored for lexical leakage, using the longest run of shared content
   words plus token overlap, and rejected above a threshold. Of 34 curated drafts, 1 was
   rejected for a 6-word verbatim run at 0.72 overlap.
3. Every draft is checked for correspondence with its source article. Does this question
   specifically match the article it came from, or would unrelated law answer it just as
   well? 8 of the 164 domain questions were dropped for drifting
   ([`reports/correspondence_check.md`](../reports/correspondence_check.md)).

**Median lexical overlap among accepted questions is 0.26.** I publish that number
rather than burying it, because it is the strongest single reason to distrust this eval
set. Anyone who thinks 0.26 is too high can discount my results. They cannot do that if
the number is not there.

**What this does not fix.** Filtering bounds the leak, it does not remove it. And it
does nothing about the deeper problem, which is that the questions still encode a
model's idea of how a person asks. A set written by a practising lawyer would be
strictly better.

## 4. Fingerprint the ground truth, and refuse to compare across definitions

**The problem.** Result files pile up. Eval sets get corrected. Nothing in a results
directory records what "correct" meant when a run was scored, so a paired test can
quietly mix two definitions of correctness and report the difference as a retrieval
effect.

**What I did.** Every run stores a hash of its ground truth, covering document ids,
article numbers and probe keys, next to its metrics. The analysis scripts refuse to pair
runs whose hashes differ, and refuse runs with no hash at all rather than letting them
through.

**What it caught.** Two eval sets in this repo share identical question ids and differ
only in which edition of a statute each gold points at (see part 9). Every other check
passes for both: same qids, same count, same filename pattern. The fingerprint is the
only thing that separates them.

It also caught a run from before the field existed (`improved_namaa`), which shared qids
with the current set and would otherwise have been compared straight against it.

**And it caught a gap in itself.** The significance script had the check. The
failure-analysis script did not, and its cross-configuration tables had been comparing
the shipped run against that unverifiable one. Adding the check changed the numbers. A
guard is only worth the number of places that apply it, which is an argument for one
shared helper instead of two scripts you trust to agree.

## 5. Verify your negatives, do not trust them

**The problem.** You evaluate a refusal mechanism against examples it should refuse.
Those examples are usually hand-written, and hand-written negatives fail in the
direction that flatters you. The author writes questions they believe are out of scope
without checking whether they are.

**What I did.** Each candidate negative gets retrieved for, and is kept only if its top
score falls below the 5th percentile of answerable questions. Anything above that gets
rejected as a negative, because the corpus can evidently say something about it. Of 40
candidates, 34 survived. One of the 6 rejects was a request for legal advice that
retrieves the statute the advice would be about.

**What it caught, twice.**

First, in my original 8 negatives, two were simply wrong. The corpus contains four
documents about French law, one titled `طلاق طبقا للقانون الفرنسى`, and three about
Saudi labour law. The gate was answering them correctly and I was scoring it as wrong.

Second, and worse, the size of the negative set turned out to be the measurement. At 8
negatives the gate reported **100% specificity**. Against 42, the same threshold scores
**61.9%**, so 16 of 42 out-of-scope questions would have been answered confidently. The
8 easy negatives topped out at -3.97, which implied a wide margin. The real ceiling is
-0.61, which sits above the answerable minimum of -1.98. The classes overlap. Perfect
separation was never available.

**The general form: a sample too small to contain your failure cases will always tell
you that you have none.** This metric corrected downward three times. 33 questions said
100%, 197 said 95%, and 42 real negatives exposed the specificity half. Every correction
came from making the test harder, not from improving the system.

## 6. Look for the confound your headline metric is hiding

**The problem.** `recall@k` is not neutral between systems that retrieve different sized
units. A 512-token window is about 2.5x an article chunk, so at k=5 one system gets
about 2,560 tokens of context and the other about 1,000. A bigger net catches more fish.
That says nothing about aim, and it quietly favours the baseline.

**What I did.** `recall@budget` fills both systems' results up to the same token budget
and asks which one puts the answer inside it. What actually constrains a deployed system
is the context window, measured in tokens, not a count of retrieved items.

| | baseline | shipped |
|---|---|---|
| mean tokens to reach the answer | 1,450 | **278** |
| answer inside a 1,024-token budget | 47.7% | **91.4%** |

**Why this is a methodology point and not a results point.** I built this metric because
quoting only `recall@k` would have been an experiment rigged in my own favour. Looking
for the confound that flatters you is a habit, not a one-off.

## 7. Say what you cannot measure

**The problem.** A reported difference smaller than the resolution of your test is not a
small effect. It is no information. Most write-ups leave the resolution out entirely,
which makes every point estimate look equally meaningful.

**What I did.** 10,000 bootstrap resamples, paired on question, 95% percentile
intervals. **Minimum detectable effect at n=197 is about 9.9 pp**, computed and printed
at the top of every significance report.

This changed decisions rather than decorating them.

- An earlier configuration scored **+21.2 pp** and failed the test (p=0.040, interval
  touching zero). I reported it as "improves retrieval, effect size uncertain" instead of
  as a +21 pp win.
- I deliberately expanded the eval set from 33 to 197 questions, which dropped the
  headline from 0.727 to 0.650 at the time while cutting the MDE from about 24 pp to
  about 9.9 pp. A lower number with tight intervals beats a higher one you cannot defend,
  and it is what later made an 8.6 pp reranker difference provable instead of plausible.
- I did not tune the prior weights, because fitting four parameters against the same 197
  questions I report the result on is circular at this resolution.

**Right now the eval set, not the retriever, is what limits progress.** The remaining
improvements look like 3 to 5 pp, which is below what n=197 can resolve. Building them
first would produce numbers I could not defend.

## 8. Separate a regression from no effect

**The problem.** A one-sided test for improvement returns "not significant" for a change
that made things worse, because a negative delta trivially fails a test for a positive
one. "Not significant" then reads as "no difference", and a harmful change ships.

**What I did.** Four verdicts instead of two: `significant`, `significantly worse`,
`suggestive`, `not established`.

**What it caught.** Five of six metrics in one model comparison were labelled "not
established" when they were significant regressions. A latency sweep reported a -7.3 pp
loss as "no detectable loss".

The same bug came back in the report text. The generator emitted a hardcoded closing
paragraph, "the improved pipeline wins on every metric", into every comparison no matter
what the verdicts above it said, including one where the challenger lost significantly on
four metrics. A reusable helper pointed at the wrong question is its own failure mode,
and correct statistics underneath do not fix it.

## 9. Notice when the domain redefines what correct means

**The problem.** Sometimes the labels are not noisy, they are answering a different
question than the one that matters. No amount of statistical care finds this. You have
to read the data.

**What I did.** The corpus repeats major statutes. I first read that as redundancy and
was going to deduplicate. That was wrong. **Egyptian laws recur as successive amended
editions**, the same rule with new provisions added, one in force and the rest repealed.

Two things fell out of that.

1. **Retrieval-time deduplication was dropping amended law.** It keyed on a
   300-character prefix, and an amended article opens identically then appends
   provisions, so it looked like a duplicate.
2. **The eval set was rewarding citation of repealed law.** 52 of 197 questions have
   gold inside a multi-edition law, assigned with no edition policy at all. In the one
   family with explicit amendment markers, **8 of 16 gold labels pointed at superseded
   text**.

**How I handled it.** The corrected eval set is written next to the original, never over
it, so the labelling change stays a paired comparison you can reproduce. Two metrics get
reported separately and never merged: rule recall (did it find the right provision, in
any edition) and edition currency (did it cite the text still in force). Families where
no member carries a version marker are recorded as co-equal rather than ordered by
guesswork.

**One trap worth recording.** Matching articles across editions cannot key on digits
alone. Gold `126 مكررا` and the current edition's `126 مكرر` are the same provision
spelled differently, while plain `126` is a different law. A digits-only match would have
"fixed" the label by pointing it at the wrong article.

**The honest caveat.** The `edition_currency` ranking prior and the corrected labels
encode the same judgement, "prefer the text in force", so part of that prior's measured
+4.6 pp is agreement with a policy I chose. The correction stands on its own (citing
repealed law is wrong, and I documented it before the prior existed) but the size of the
effect depends on the labelling, and I would not quote +4.6 pp without saying so.

## What it cost, and what it caught

The harness is roughly half the code in this repo and considerably more than half the
time. Here is what it returned.

| what it found | what would have happened otherwise |
|---|---|
| a cross-encoder I picked from 4 examples was the **worst of 4** at n=398, worse than no reranker | I would have shipped a model that degrades retrieval |
| "the Arabic reranker wins" had only been tested against the wrong baseline. Against `bge-reranker-v2-m3` it **loses by 8.6 pp** | a false claim, live in a config comment for weeks |
| an Arabic-native embedder was **significantly worse** than its multilingual base on 3 of 6 metrics | a plausible choice that is quietly worse |
| a stemmer I defended in a code comment on linguistic grounds **lost to lemmatisation by 13.8 pp** | a correct argument producing a wrong decision |
| contextual enrichment, HyDE and multi-query all **rejected**, two significantly worse | three fashionable additions shipped on vibes |
| the guardrail's 100% specificity was actually **61.9%** | a published safety claim that was false |
| "reranking hurts" was true of one model, not the technique | a component-level conclusion that does not generalise |

Six of those seven correct something I had already concluded, and in three cases already
written down. That ratio is the argument for the method.

## Limitations of the method itself

Being critical about the evaluation, not just with it.

**It is largely self-referential.** Questions drafted by Qwen2.5. Negatives written by me
and screened against my own retriever. The faithfulness judge is the same model family as
the generator. Prior weights set by my judgement. Edition policy chosen by me. It is a
large apparatus resting on one person's calls, and those calls are correlated with each
other.

**The judge is measured, and weak exactly where it matters.** I validated it against
corruptions where the label was known by construction. 100% detection on inserted
negations and swapped actors, but **50% on altered numbers**, which in legal text are
sentence lengths, fines and filing deadlines. That is the most consequential error class
there is. Overall 75% detection, 16.7% false flags.

**Coverage is narrow.** 19 laws across 8 domains, not 1,997. Retrieval always runs
against the full 2,434-document corpus so the haystack is full size, but the needles are
clustered.

**The rigour went where it was easiest.** I measured retrieval to three decimals and took
it from 0.376 to 0.782. Answer faithfulness sits at 0.845 with 56% fully grounded, I
measured it once, and it is still listed as future work. A methodology that reliably
improves the component you enjoy measuring is not yet a methodology for improving
systems.
