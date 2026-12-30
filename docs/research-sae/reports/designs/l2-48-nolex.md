# L2.48: did lexical scores help learn better semantic weights?

[Withdrawal](../l2-47-withdraw.zh.md) · [Optimizer and folds](l2-44-background.md) · [Dynamic competition](l2-46-refresh.md)

Only FiQA historical FIT (3,096 rows, 3,095 components), 57,600 articles.
Do not open any other partition. Compare **Fresh**, trained with no lexical
score in its prediction, gradients or competitor selection, with **B**, the
out-of-fold t4602 Refresh semantic-only replay. B is not a retrained
baseline. This is one matched algorithm contrast, not an estimate of all
effects of lexical information. Keep the same frozen query-key statistics
and training-fold standardization (including word rows), original
training-only temperature rule from the common half-lexical reference,
and frontier-derived per-row competitor count. These controls use lexical
metadata; do not describe Fresh as independent of all lexical information.
There is no BM25 posting traversal in the new learned score or its inference.
Use only SemanticCap keys and D192 columns for both serving paths.

- Recompute and verify IDs, fold assignment, precision, reference metrics,
  parent hashes, and B from frozen predictions. Require agreement of B with
  c4701. Keep the entire aligned input layout but zero out lexical
  coefficients and replace all nonscoring columns with a discarded sentinel.
  Check gradient and forward parity on 32 and 256 examples before fitting.
- Same residual head starting at Anchor, seed 24401, optimizer, batches,
  fold order and five passes as t4602. Derive current opponents from the
  score without words at each step with the same CPU FP64 rule, verify
  first-step consistency. No early selection. Freeze all folds then evaluate
  the whole corpus in FP64. Compare keys, work, same labels and tie rules.
- Primary Fresh minus B: cluster-paired 95% interval on nDCG@10, 4,096
  draws seed 23901. A positive lower bound and R@100 lower >= -.002
  supports dropping lexical scoring during training. An upper bound below
  zero supports retaining it as a training signal. Otherwise unresolved;
  report the interval, do not infer equivalence. Anchor, original Q64,
  D384 hybrid and Refresh are required references. To justify replication
  require at least .005 nDCG gain and lower > 0 vs each of Anchor, Q64
  and D384 hybrid, R@100 lower >= -.002, and no higher visits than Anchor.
  Only a FIT screen; no promotion. If it fails, stop trying to win by
  shrinking or rescaling the same lexical channel on this background.
