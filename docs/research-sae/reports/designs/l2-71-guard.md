# L2.71: use the unlabeled frontier as a metric, not a negative

[Series](l2-series.md) · [Background](../l2-44b-background.zh.md) ·
[Transfer gap](../l2-62-transfer.zh.md) · [Explicit judgments](../l2-64-prior.zh.md) ·
[Target population](../l2-66a-bn.zh.md)

## Why this intervention

Learning a global preference on judged examples can promote unjudged
documents even more. Labeling them all negative is not the only other
option. Treat the local score differences between those documents as
quantities to *protect*. This is an offline change of metric, not a new
retrieval stage or a rule to downweight high-DF terms.

Use no labels or rankings from any readout or teacher.
Fit once on j6401/j6402/j6403 ANTIQUE FIT, 1,455 questions, 16,263
retained judgments, 403,666 documents. Test once on the locked
531 informative Bengali TRAIN FIT questions (529 groups), their 3,991
retained judgments against all 297,265 passages. Use L2.70 panel identities
only, not its model scores. Do not consult j6614. No label-based target
calibration. These are exposed training sources and not independent
confirmation, even on success. The experiment is independent of the
L2.70 decision; do not use these questions for distillation validation.

## Frozen basis and scale

Use original Q64 / D192 and original lexical channel with the original
corpus calibration. Partition the terms of each query into 15 groups:
cross the four semantic weight ranks 1–4, 5–16, 17–32, 33+ or the
single lexical type with collection DF fraction <.01, [.01,.10) or
>=.10, giving at most 15 occupied types.
Break weight ties by smaller key ID. Counts use all indexed documents.
Use FP32 inputs, float64 accumulation and optimization. Feature vector
x(q,d) is each group's contribution to the baseline, so its sum is
exactly the Hybrid score up to accumulation error. A coefficient change
v is compiled into query weights by multiplying by 1+v[group], no
additional posting, no candidate lookups, no change to query or document
support. Verify this against direct token contributions.

For each source question take the first 100 positive-scoring documents
outside *all* its retained judgments by descending baseline, ties by
ascending document ID. Fail if insufficient. Let s be their baseline score
RMS. Let C_q be the population covariance of x/s on these 100 documents,
including implicit zeros, and C its mean over all fit questions. Then
v' C v is exactly half the mean squared change of a score difference
between two independently drawn background documents of the **same**
question, scaled by s. It does not bound drift on a new collection, or
fix a common shift relative to judged items. Report those limitations.

## A one-step trained encoder, no sweep

Let g be minus the gradient at the frozen scorer of the mean logistic
loss on strictly ordered **human** pairs. Use (x_better - x_worse)/(.1 s)
as each pair's input. Average uniformly within a question and then
over informative questions. No unjudged document determines a label.
Let lambda = trace(C)/15. For nonzero g and lambda use directions:

- Guard (only candidate): solve (C + lambda I) v = g.
- Diagonal: same with the off-diagonal terms removed.
- Plain: g, no preconditioning.
- Misaligned: permute both axes of C with the same single NumPy
  default_rng(27101) permutation of 15 coordinates. Keep g unchanged.

The Guard direction maximizes the linearized improvement under a
quadratic budget with that ridge. This does not imply retrieval gain.
Normalize each direction to unit L2, compute each true RMS sqrt(v' C v).
The shared budget is .25 times the smallest of these four RMS values.
Scale each direction to that exact budget, so every multiplier lies in
[.75,1.25]. Abort on degeneracy. The comparison holds *actual source
background change* constant, not parameter norm. Confirm via a separate
replay of per-document scores and report source loss and norms. Seal all
four vectors before any target score.

## Evaluation and gate

Use all 531 questions, no subgroup selection. Include Hybrid, Semantic
and Lexical. Positive scores, tie-expected binary nDCG@10, R@100 and
judged top-ten coverage. Unknown is not credited. Also report strict
positive-negative accuracy (half ties) but never promote on it alone.
Check first 32 via independent complete sorts and verify all 5,113
human pairs. Report posting counts and mean/p95 DF work (exact equality
per query to Hybrid required of all fitted arms). For all comparisons
to Guard use the same 4,096 paired normalized-question cluster resamples
seed 27101. Require Guard nDCG@10 gain >=.005 against both Hybrid and
Semantic, >=.002 against Plain, Diagonal and Misaligned; positive 95%
lower bounds on each gain and R@100 lower bounds >=-.002 on the same
five comparisons. Record question wins/losses at tolerance 1e-9.

If any gate fails, retire this one-step metric and feature combination.
Do not change the ridge, binning, impact budget or sample after scoring.
Passing only permits designing a fresh transfer test, not a model or
cost claim. Neither branch permits selecting a winning control or
reopening held panels. CPU only, single locked job, no production change.
