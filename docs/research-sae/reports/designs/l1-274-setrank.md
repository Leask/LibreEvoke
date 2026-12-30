# L1.274: train from a conditional exact set rather than independent votes

L1.273 found that judged competition contributes more than simple
positive exposure, without replacing H. Do not tune that proxy.
Train a one-query head directly from complete L1.245 TRAIN lists.
No use of L1.211 in fitting, US FIT, L1.22, reranking or deployment.
Pilot 32 per site before 2,048. Reproduce its fitted parameters and
metrics before the expansion. Fit each source before evaluating the
other. Do not reassign any product or query.

Let e mark the k exact items among n graded items, s their logits.
Conditioning on k, the probability of a subset of that size is
proportional to exp(sum of its scores). Compute the exact partition
and gradient in log space, not by sampling or ordered permutations.
See [conditional logistic regression](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/clogit.html).
This differs from L1.184: the exact items must be selected together,
not just any one interchangeable slot. No tie-breaking label.
Lists with k=0 or k=n carry zero loss and remain in evaluation.

Minimize n/(2k(n-k)) times the negative log probability per
informative list. Compare mean logistic loss across all k(n-k)
positive-versus-other pairs. At equal logits the two derivatives
are exactly -1/(2k) for each E and 1/(2(n-k)) otherwise. This
controls the initial per-question scale, not the full curvature.
Use both L1.264 lexical channels equally. Base logits are unchanged
semantic score plus lexical score times the average of the two
source parity scales. Center within each full list and divide by
one source RMS within-list SD averaged in variance over queries
and channels. This is a training-only calibration.

Features X are exactly L1.268 on Q64. A product's design row is
D X centered over its slate, normalized by one RMS row norm
(query balanced over the same informative training lists).
Optimize a linear correction added to the base logits. Unit RMS
design gives penalty ||beta||^2/(2*768). L-BFGS-B, zero initial,
at most 128 iterations. Report the norm-squared gradient bound
on suboptimality from strong convexity; require this <=0.01%
of achieved decrease. No early selection by ranking.

Test conditional, ordinary H ridge (replay L1.268), pairwise,
conditional with zero base, conditional with shuffled labels
(seed 127401, source list index), raw, negative raw, unchanged,
mirror of conditional and fair independent orientation. Map beta
back to semantic units before the standard L1.271 FP16 action;
no product information at encoding. Loss training is continuous;
test ACTUAL legal allocations on source lists too. Apply L1.268
ranking gates, including pure and private retention, paired
screens for both hybrid views, W and P against all controls and
both transfers required. Report source fitting and opposite
ranking separately. No promotion from training objective gains.
