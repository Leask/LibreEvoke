# L2.70: do offline teachers actually repair the student's human errors?

[Contract](l2-series.md) · [Bengali source and separation](../l2-66a-bn.zh.md) ·
[JP](../l2-2d-dense.zh.md) · [FiQA](../l2-42a-teacher.zh.md) ·
[Hidden positives](../l2-63-veto.zh.md) · [Slot ceiling](../l2-69a-slot.zh.md)

## Test the training signal before paying for distillation

A single exchange can fix few known human inversions on ANTIQUE. Do not
search for more exchanges on those labels. Instead ask whether a dense model
and a pairwise model know something *additional* about the much more
abundant continuous ordering decisions on a separate source. This is not
a test of joint swaps or a proposal to deploy either model.

[DeeperImpact, sections 2.2.2 and 2.2.3](https://arxiv.org/html/2405.17093v1)
uses diverse mined opponents and a cross-encoder to train for a single
inverted pass. [Adaptive sparse supervision, section 3.3](https://arxiv.org/html/2610.21877v1)
also distinguishes aligning support from distilling ranking. These are
motivations, not evidence of transfer to mSlideOn or Bengali. Here there
are explicit negative judgments rather than an assumption that every other
retrieved document is negative. Do not use or download MS MARCO. Measure
net repairs, not a teacher's success only on the student's wrong pairs:
if accuracy differences are averaged per question, their difference is
exactly the mean of gains minus losses on a paired preference.

## Immutable panel and negative control

Only the j6611 MIRACL Bengali TRAIN **fit** topics with both grades after
the original article and alias purge. All 531 informative questions
(529 distinct normalized queries), 3,991 retained edges to 3,530 unique
passage IDs. Expect 5,113 positive-negative pairs, of which 3,434 across
article boundaries in 508 questions. Keep the 448 other fit questions
out of pair denominators and report them. Not a search benchmark, no
readout, no scoring unused queries. The same chosen panel is used even
if L2.66's own primary fails. Do not import fitted passage heads.

Use each original query and a one-to-one assignment of wrong queries
minimizing the sum of absolute differences in Unicode string length
(SciPy linear assignment in the fixed fit order). Forbid the same
normalized question or any shared judged article. Use the *original*
candidate texts and grades under this perturbation. The placebo controls
generic passage salience but not the semantics of arbitrary wrong queries.
No manual choice by score. Raw texts and IDs remain on Rio.

## Fixed computations

1. WeMM-Embedding-Omni-9B: previously pinned pure-text loader, offline
   BF16 SDPA, stable length batching up to 4. Encode each distinct passage
   ID once and each topic once; float32 unit vectors; cosine with the true
   and reassigned question, float64 dot. Require the original probe and
   agreement >=.998 with individual encodings for the first two Bengali
   queries and passages. Freeze vectors, alignments and scores.
2. Qwen3-Reranker-0.6B: existing pinned BF16 yes-minus-no head. Prompt
   instruction "Given a question, retrieve passages that answer the
   question." Both teachers see full stripped queries and the first 768
   Unicode code points of stripped title + newline + body. Report clipping.
   Use original and reassigned queries. No extra document truncation by
   our runner. Require >=.995 cosine agreement in the first batch of
   logits against a second batch order with different padding and finite
   nonconstant outputs. Freeze scores. Neither GPU job reads student ranks.
3. Both stages run in prefixes 32, 256, full (unique documents in order of
   first appearance for dense; questions for the cross-encoder). Byte
   check emitted arrays. Stop on identity, capacity, or pairing failure.
   When possible retain failed attempts and report them separately.
4. H is j6612 semantic dot plus j6613 frozen lexical scale times BM25.
   Reuse the existing student inputs, which have their own tokenizer,
   limits and full lexical field. Verify the exact source and fit sample.
   No use of j6614 metrics, no fitting a blend on observed outcomes.

## Single diagnostic and consequences

Within each retained question standardize each channel by subtracting
its mean and dividing by population SD (constant channel -> zero).
This is for testing additive information only, not a serving algorithm.
Use equal coefficients, no sweeps. Round the resulting standardized sums
to a common 1e-12 grid for both metrics. The first synthetic-only t7001
check found that exactly opposed channels could round into a strict win
at native precision. No teacher outputs were produced before this fix.
D and C denote dense and cross scores,
D0 and C0 their wrong-query versions. All gains below are absolute.

* **Stage D**: H+D must improve strict pair accuracy by >=.01 on H and
  H+D0, with positive paired 95% lower bounds against both. Require
  nDCG@10 not worse in mean against H and nonnegative accuracy difference
  on outside-article opponents against H.
* **Stage C**: H+D+C must satisfy the same pair criterion against H+D,
  H+D+C0 and H alone, with nonnegative mean nDCG and outside accuracy
  against H+D and H. Report corrections and damage where both H and D
  separately fail or succeed; if the joint score corrects no strict
  error missed by both teachers' inputs H and D, C cannot advance.
  C is a test of the triple, not permission to train C alone.

Score question-weighted strict human pairs, ties count half; tie-averaged
binary nDCG@10 within judgments only. Use 4,096 paired resamples of
normalized question clusters, seed 27001; same draws for all contrasts.
Gross gains/losses include ties proportionately. Include source overlap,
per-arm scores and outside counts. Nonnegative outside guard is a point
check, not independent statistical support. Resampling cannot remove
pretraining exposure, shared documents or placebo dependencies. A pass
only permits an offline distillation pilot with a matched control and
**full** retrieval evaluation on a separately locked population.
If both fail, do not distil either on this source, switch to a separate
human-supervision source or mechanism. No production, held panels or
online teacher.
