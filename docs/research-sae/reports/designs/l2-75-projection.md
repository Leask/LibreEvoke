# L2.75: transfer a token-level projection, not eleven summary statistics

[Contract](l2-series.md) · [Loss test](../l2-74-shape.zh.md) ·
[Atom churn](../l2-31a-drift.zh.md) · [Earlier adapters](../l2-11a-rank.zh.md)

## Why change representation

The source teacher conveys ordering beyond a mismatch. The shared
summary head moved very few held rankings. Learn the metric in the
actual pre-head token space, separately testing whether consistent atom
identity and token locality are necessary. Unlike the historical JP
low-rank and full-matrix runs, this uses the Q tower only, a frozen
document side and support, and cross-fitted full retrieval. No new data.
This is a trainable residual readout of frozen token vectors, not a
claim of training the backbone or testing code reselection.

## Projection and extraction

For each original Q64 key i, take the valid head-input token h_i with
largest raw pre-gate logit for i, ties by first position. This selection
ignores the token top-32 mask; do not call it exact attribution of the
original pooled weight. Include valid markers. Normalize h and the rows
e_i of W_enc.T @ lift.weight to unit length. Keep mean of all valid
normalized tokens, **not renormalized**. A new trace is needed: d7301
retains only summary columns. Reuse all original Q64 codes; do not
re-encode documents, dense teachers or sealed data. Verify original
query replay >=.95, offsets, norms, raw maxima and stage pins. Check 32,
256, all 531 in one pass. Save only selected numeric witnesses on Rio.

Train W (128 x 128, zero start), with spectral norm <=.25. Define

    a_i = e_i^T W h_i
    w'_i = w_i (1 + a_i - sum_j w_j a_j / sum_j w_j)

Cauchy-Schwarz gives |a_i|<=.25, so each multiplier is in [.5,1.5].
Mass, support and lexical weights are fixed. Only the sparse query
changes; no corpus reads at inference. Valid on the original support
even if re-encoding in another batch changes low-ranking keys. The
residual is linear in W and can be compiled on the atom side as E W.
No latency claim; report size and full scoring work.

## Training protocol before any fit

Use the exact a7401 fold, opponent and mismatch arrays, identical
L2.74 score scale and equal question weighting; no prior fitted head
enters the update. Train all arms separately on each of the five train
sides. Human logistic plus one unit of row Pearson loss to WeMM on
the 32 other unjudged passages plus ||W||_F^2/(2*128). No auxiliary
term for Human. True teacher and placement identity are distinct tests:

- **Token**, only candidate: as above.
- **Wrong**: same, with the fold-local wrong query for teacher scores.
- **Human**: same representation, no teacher.
- **Mean**: replace every h_i by the query's all-token mean.
- **Scramble**: index e by one default_rng(27501) permutation of the
  entire 32,768-key dictionary, identical in all folds. Retain actual
  tokens, original atom IDs, values, and inverted lists. This tests
  structured directions, not removing the identity of the postings.

Use deterministic full-batch conditional gradients, not a sweep over
ranks or step sizes. [Scion](https://www.epfl.ch/labs/lions/research/scion/)
motivates norm-constrained linear minimization. For G=U S V^T use the
spectral-ball vertex -.25 U V^T. This minimizes <G,B> by duality with
the nuclear norm. At each step try fraction 1 then halve, at most 30
trials, until actual loss decreases by >=1e-4 times the predicted
linear improvement. Stop after 32 accepted steps or gap <=1e-9.
Run in FP64, disable TF32. Check gradients independently and record
pre-guard losses. If the final training human loss exceeds Hybrid,
interpolate toward the trained Human matrix to the furthest feasible
point on this segment by 48 bisections. This is a convex constraint
on affine scores; a feasible endpoint is required. Record the retained
fraction. Do not touch held labels during fitting or guarding. No
random initializations or optimization restarts. No convergence claim.

## Fixed readout

Report training loss and held gaps to separate overfitting, and
score each held query only with its own training complement. As in
L2.74, compare identical full collection, coverage, strict accuracy,
and fixed teacher bank concordance. Full-sort first 32 per arm.
Verify actual scores of all retained judged rows. Preserve a7402
frozen metrics and Shape as a paired fixed reference. Repeat 4,096
paired component bootstrap draws, fixed heads, seed 27501.

Advance only with mean nDCG@10 gains >=.005 over Hybrid and Semantic
and >=.002 over Human, Wrong, Mean, Scramble, and Shape, all seven with
positive 95% lower bounds and R@100 lower bounds >=-.002. Require
equal DF-work to Hybrid for every query. A win permits planning an
independent transfer, not certification. No Hindi access now. If
source gains fail to transfer, do not scale matrix size or retune on
these labels. Check whether available supervision covers relevant
competition before considering further data or backbone work.
