# L2.65c–d: index-side contrast between a passage and its siblings

[Supply gate](l2-65a-article.md) · [Encoding gate](l2-65b-pass.md) · [Series](l2-series.md)

Conditional on both gates passing. The question is not whether multiplying
all scores of a document by one number works. A posting can be frequent
within a particular article but rare in the collection or vice versa.
Can the first distinction add any information to the second? Compare
[DAPR](https://aclanthology.org/2024.acl-long.236/) on the role of document
context and [DeepCT](https://arxiv.org/abs/1910.10687) on indexing learned
weights. Neither implies this estimator works. Unlike
[L2.34](../l2-34a-keyrank.zh.md) no global ranks are used. Unlike
[L2.33](../l2-33a-bipolar.zh.md) no posting list is split, no extra key
is read and no dense vectors are needed. Only the existing article boundary
is used to compute background evidence. Not a comparison of languages.

## Features and frozen controls

Use j6502 Q64, D192 and the existing word BM25 procedure over the same
title-newline-body text. Alpha is 0.10 times the semantic/lexical ratio of
top-ten RMS on every fit question, with no filtering by grade. For a
nonzero document impact x for key k, m is the mean impact in *other*
passages of its article, including zeros. Let r = (x - m)/(x + m).
For singletons define r = 0. Within each channel and global DF bin
(<1%, 1 to <10%, >=10% of all passages) split the posting's training
score into x(1+r)/2 and x(1-r)/2. Multiply the two parts by fitted weights
in [0.5,1.5] and add. At index construction the result is one positive
FP16 impact on the original key with minimum positive FP16 for underflow.
Apply bounds and verify support. No change of passage membership,
query-time grouping, or added field at retrieval.

- **Sibling**: the twelve coefficients above, sole primary candidate.
- **DF**: tie sibling weights within each bin (six coefficients).
- **Mix**: tie all bins within each channel (two coefficients).
- **Sham**: same as Sibling after permuting r within channel, key and
  article size class (one, 2–4, 5+), seed 26501 (semantic), 26502 (word).
  Report fraction of postings actually changed.
- Frozen Hybrid, Semantic, Lexical. No model selection based on these.

Fit only retained positive-negative pairs from the same query. Each
informative question has equal total mass, uniform over pairs. Fit all
models from ones by minimizing mean softplus of the negative pair margin
plus 0.001 times half the squared distance to ones per expanded coefficient.
Use a common temperature of 0.1 times fit semantic top-ten RMS.
Convex box-constrained L-BFGS-B, <=256 iterations; require projected
gradient infinity norm <=1e-5. No pseudo-negative, tuning sweep or grader.
Freeze all models before reading held grades.

## Single evaluation

Every one of the reserved mechanism-readout questions against all 131,924
passages. Binary nDCG@10 and R@100; no-positive questions score zero.
Only positive scores returned; tie expectation and full-sort audit for
the first 32, judged fraction of top ten and within-judgment pair accuracy
as diagnostics. Unknowns get no gain, never used as training negatives.
Also report known comparisons with a same-article negative and those
with a negative outside all positive articles, never select by subset.
Question means, paired cluster bootstrap by normalized question, 4,096 draws
seed 26501. Count nonzeros, index array bytes, mean/p95 DF work as in
[L2.64c](l2-64c-prior.md). No latency inference from DF.

Require Sibling >=.005 nDCG@10 over each frozen semantic system and
>=.002 over Mix, DF and Sham, all lower 95% bounds >0, with R@100 lower
bounds >=−.002 against both frozen semantic systems and identical support
to Hybrid. No other outcome qualifies this mechanism. Report unfavourable
results as such; do not select another prior or tune on this readout.
This is not an independent generalization claim, a comparison to strong
dense or a cost victory.
