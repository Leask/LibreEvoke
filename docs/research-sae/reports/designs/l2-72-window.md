# L2.72: learning full-corpus rank utility over a continuous channel ratio

[Series](l2-series.md) · [Single comparison windows](../l1-25-interval.zh.md) ·
[Whole-query vs key decisions](../l2-39a-marginal.zh.md) ·
[Hybrid benefit](../l2-66-bn.zh.md) · [Fixed quota](../l2-68-transfer.zh.md)

## Question and population

Can the student decide how much literal evidence to keep **before**
touching any posting, at the cost of an unchanged D96 retrieval? The
test is not whether some ratio works in retrospect. Hold a whole domain
out of model fitting and ask whether within-interval utility trains a
better decision than pointwise utility at the same action centers.

[Bruch et al.](https://arxiv.org/abs/2210.11934) motivate a learned
constant as a serious control. [Query-Adaptive Hybrid Search, section on
predictor training](https://www.mdpi.com/2504-4990/8/4/91) predicts a
discrete nDCG landscape rather than regressing a single optimum. We
integrate the actual rank changes of judged documents over a log-ratio
interval. Unlike L1.25 (two strict signs), L1.265 (oracle on comparisons)
or M352 (low/high anchor), these targets include every candidate in the
inverted index and the positions and gains of all known relevant rows.
No online rank fusion or query-time normalization by results.

Before training, use only these two previously exposed FIT populations:

- ANTIQUE j6401..3, 1,455 questions, 16,263 retained grades, 403,666
  indexed documents. Gains grade minus one, relevant for R@100 if
  grade >=3. Keep all rows, zero if no relevant answer.
- FiQA f3901/m3901, 3,096 questions, 3,095 components, 57,600 documents.
  Unit positive gain; all known positives count toward recall.

Use each as sole training source for the other. No readout, seals,
dev/test or extra training data. Neither corpus is independent
confirmation. Prior exposures, shared documents, incomplete labels
and possible pretraining overlap remain. No Bengali labels, teacher
scores or decisions from L2.70/71. Uncredited retrieval results are
not negative examples. Earlier lexical scales are not refit.

## Intervention and integral

Use original calibrated FP32 queries, FP16-representable document
weights, float64 dot accumulation. Keep Q64, cut each D192 semantic row
to its first 96 by the existing routine. Do not cut lexical terms. For
each document i, s_i and b_i are its semantic and already scaled lexical
score. The encoder can multiply its lexical weights by 2^c for one of
c = -3,-2,-1,0,1,2,3. No new postings or list accesses. All compressed
arms have identical document support and query DF-work.

For training, assign action c the average full-corpus nDCG@10 for
t uniform on [c-0.5,c+0.5] and score s_i + 2^t b_i. For each positive
gain line, a competitor changes its order only at a positive crossing
of two lines. Sort those crossings, accumulate the number above, and
integrate the expected discount over each open cell by its log width.
Permanent ties share the occupied discounts, even at rank 10. Isolated
ties have zero integral measure but must be averaged at inference. A
zero line never returns. An unnormalized score at the upper endpoint
below the tenth score at the lower endpoint excludes a competitor
throughout that interval because all coefficients are nonnegative.
Only use safe pruning. Verify with brute-force cell sorting in synthetic
tests, a 32-question prefix per domain, then 256 and full. At the
prefix compare direct full sorting at one rotating center per row and
a separate midpoint quadrature bound: the absolute integration error
cannot exceed the sum over gain-normalized positive lines of their
discount variation times the mesh width. Use 32 equal cells per action.
Retain the prefix in the final result, not as a replication.

## Fixed learner and baselines

Only query and index-directory features. In each channel take log1p of
the number of keys, log1p sum of query weights, maximum normalized mass,
squared normalized mass sum, weighted mean of log((DF+1)/(N+1)),
and its weighted standard deviation. Empty channel -> six zeros.
Use source means and population SD (constant -> 1), clip to [-5,5] and
center on the source clipped features. Center each seven-value response
on its own mean. Predict all outputs by multivariate ridge with intercept,
mean squared error summed over actions plus 0.1 times squared Frobenius
norm. Take the largest fitted utility; on exact ties prefer the original
ratio, then smallest absolute shift, then smaller c.

1. **Window**, only candidate, learns integrated utility.
2. **Point**: same estimator trained on exact utility at the seven centers.
3. **Static**: best mean integrated utility on the source.
4. **StaticPoint**: best mean center utility on the source.
5. **Shuffle**: same as Window with one permutation of source response
   rows, default_rng(27201) reset per source.
6. **Cut**: compressed baseline c=0. **Full**: uncompressed original
   D192 hybrid. Also report full semantic alone and lexical alone.

Write all source weights and statistics before applying them to opposite
corpora. At inference apply chosen coefficients directly to the original
query with a single mixed score stream. Recheck scores by separate
channels on the first 32. Use positive scores only; ties in nDCG@10 and
R@100 receive the mean of the occupied discounts or hit indicators.
Record all question deltas, selected centers, per-index counts,
mean and p95 DF-work. Byte counts below refer to int32 absolute ID,
FP16 and int32 directory array estimates, not latency or server costs.

## Decision before any outcomes

Report both domains, but judge equal-domain macro effects. Bootstrap
4,096 times with paired draws by ANTIQUE question and FiQA component,
independent RNG streams 27201 and 27202 respectively. Report per-query
wins and losses at 1e-9. Require macro nDCG gain >=.002 with paired
95% lower bound >0 over every compressed control, and lower bound
>=-.002 vs Full and full Semantic. Require macro R@100 lower bounds
>=-.002 vs Full, full Semantic and all compressed controls. For each
domain the Window nDCG change vs Cut must be nonnegative. Require lower
mean and p95 visits and lower estimated bytes vs Full in both domains.
The resampling treats the fitted heads as fixed; shared training sources
and earlier exposure prevent any confirmation claim. No reward for a
post-hoc control winner or a hindsight upper bound. On failure retire
this interval predictor, do not adjust bandwidth, features or grid on
these labels. A pass licenses a genuinely new held source only.
No service, production or retrieval changes.
