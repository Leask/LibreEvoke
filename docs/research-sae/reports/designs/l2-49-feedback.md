# L2.49: corpus-only error feedback on the document side

[Series](l2-series.md) · [Prior allocation](l2-19a-allocate.md) · [Teacher projection](l2-26a-projector.md) · [Reference](l2-44-background.md)

**Before computing new scores.** Change neither the query encoder nor the
lexical coefficient. Can document coactivation predict where to return
the score lost to deleting half the semantic postings? Unlike L2.19 this
changes values, not list lengths, after a common per-document cut. Unlike
L2.26 this takes no real queries, target labels or dense teacher as input
to the compressor. Its training distribution may be a bad proxy. This is
an index-time mechanism test on the same exposed 3,096 historical FiQA
FIT queries, not a validation or a new hybrid candidate.

[LoRANN](https://arxiv.org/abs/2410.18926) motivates modeling inner
products rather than vector distance. [SparseGPT](https://arxiv.org/abs/2301.00774)
motivates compensating pruning errors. Neither establishes the following
rule for retrieval postings.

## One step, no fitted hyperparameters

Take the 57,600 original D192 rows. Form X from their 64 strongest
entries, L1-normalize each nonempty row. G = X transpose times X.
On a document keep its strongest 96 keys K (ties by ascending index),
remove the others T. Approximate the missing score X_T d_T using only
nonnegative increments u on K. Let r = G_KT d_T and b = G_KK 1.
The change in squared error across all proxy rows satisfies

$$
u^\top G_{KK}u - 2r^\top u
\leq \sum_i (b_i u_i^2 - 2r_i u_i).
$$

The difference is half the sum of G_ij times squared increment differences
over ordered retained pairs. Therefore take u_i = r_i / b_i (0 for b_i=0).
For zero b the retained column is zero in X. Round final weights once
through FP16, verify the upper bound remains nonpositive per document,
and check the actual proxy error directly on a deterministic prefix.
This is a majorized update, not an optimal solution or a rank guarantee.
Compute G in row blocks, never materialize the full dense Gram matrix.

## Controls and decision

- Cut, Add and Shuffle all have **identical support**. Shuffle permutes
  the pre-round increments within each document with seed 24901; report
  post-round mass mismatch. Use FP64 full-background tie-aware scoring,
  no replacement of missed positives or more queries. Check the original
  SemanticCap Anchor and Anchor plus all words (All) against t4602.
  Keep the exact same query keys and lexical lists for each respective
  comparison. Freeze both document variants before measuring retrieval.
- Require numerical agreement with dense calculations on toy inputs and
  prefix checks (32 then 256, same corpus moments), then evaluate all
  rows. Report proxy bound, actual raw score error and fixed reference
  top-10 versus point-11 score-gap error on FIT, and both retrieval
  metrics. Error improvements alone do not count. Report posting count,
  mean and p95 list visits including words in hybrid conditions. These
  are not measured latency or file size.
- Primary: Add vs Cut and Add vs Shuffle **without words**. For mechanism
  replication require nDCG@10 gains >= .001 with paired lower bounds > 0
  vs both, and nDCG@10 / R@100 lower bounds >= -.002 vs Anchor.
  Require the same noninferiority vs All with words, no higher mean or
  p95 visits, and at least 20% reduction in both visits and posting count
  for each path vs its D192 reference. Use existing 4,096 paired
  component resamples, seed 23901. No selection by favorable stratum.
  If this fails, do not tune the compression fraction on these queries.
  No access to the L2.39 readout, DEV or other sealed sources.
