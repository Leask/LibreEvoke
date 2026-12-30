# L1.246: finite, list-level intervention regression

No more threshold tuning on L1.243 or fitting on its shared products.
Use L1.245 only as TRAIN. Train on ES and apply to JP, and the converse,
without borrowing any target-side statistics. Limit to the common
locked prefix. Also replay the independent encoder on the L1.211 TRAIN
episodes of the destination market. This is diagnosis, not confirmation.
Keep the query/document encoders fixed except for one Q64 allocation.
No held-out panel, no per-query candidate-dependent inference.

## Query-balanced signal

Use all 63 balanced rows of a 64-dimensional Sylvester sign matrix,
independently permuting columns and tie order per training query. For
each row, apply the existing feasible allocator and its exact negative.
These are orthogonal input signs, NOT orthogonal physical movements:
account for the realized allocation. The inference rule only needs a
single allocation. Use fixed order for tied scores, identity of the
lists, strict accuracy and nDCG@10 exactly as L1.245. Let y be the
difference of mean list utility (half strict accuracy, half nDCG)
between the two actions. Undefined metrics contribute zero difference.
No discount tuning. If L1.245 passes the reflection split screen, add an
accuracy-only diagnostic using the average half delta when both half
deltas agree strictly, zero otherwise. It cannot replace the primary. Never count the 63 directions as 63 separate queries.

Build seven atom features: centered within-query midranks of Q weight,
document frequency, unconditional document impact standard deviation
and conditional mean positive impact, plus products of weight rank with
each other rank. Pool both L1.132 unlabeled document banks, fixed across
sites. Ranks in [-1,1]. Regress y on X = movement times features divided
by the one-sided mass. Minimize the sum over queries of mean squared
error over the 63 probes plus unit ridge. Record per-query Gram matrices
and right hand sides. A query with no variation supplies zero preference
gradient at zero, NOT evidence for a negative direction. Evaluate
whether keeping zero-response curvature overwhelms useful supervision
by reporting active query counts and ablation using only active queries.
The sign and relative ordering of predicted utility assign mass; no
output from a slate or other query is needed at inference.

## Checks and controls

Pilot first 32, then 256, then all per market. Verify the training rows
and independent encodings reproduce on prefixes; the fitted coefficients
need not match across sizes. Track offline ClearML for training. Compare
to untouched, raw strength, reflection, strength minus frequency,
trained model with a random sign flip per entire training query, and
the negative of the learned action. Separate accuracy-only and head-only
training as diagnostics; do not promote either post hoc. Require exact
same support, FP16, movement, capacity and mass for all active methods.
Also evaluate a random equal-probability orientation of the learned
actions, independent per query, with joint probabilities for reversals.

Primary must beat each control in both destination full-list metrics,
strict W and P on old destination reversals and retain private accuracy
vs unchanged and raw. No pooling to rescue a failed direction. Count
per-query utility differences and a 2,000-draw paired query bootstrap
lower 5th percentile vs raw for context, not a formal population claim.
A pass justifies a subsequent US hybrid FIT check, not release or panel
access. A loss requires identifying whether training and held list utility
diverge, or whether list gains do not transfer to opposite preferences.
