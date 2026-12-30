# L2.73: distil local competition through the depth of a query atom

[Contract](l2-series.md) · [Teacher decision](../l2-70-teachers.zh.md) ·
[Static transform](../l2-71-guard.zh.md) · [Token collisions](../l2-57-token.zh.md) ·
[No pooled metric claim](../l2-64-prior.zh.md)

## Why this trial

H + WeMM helped on the judged Bengali lists, but this does not license
ordering all unseen passages as negatives. Unlike a strict preference,
a teacher margin between two unjudged candidates supplies a direction
without saying whether either beats a judged positive. Use **only**
these local margins for the auxiliary objective. Strict preferences are
trained using human grades alone. No Qwen scores or deployment teacher.

[Hofstaetter et al.](https://arxiv.org/abs/2010.02666) motivate margin
distillation across architectures. [Skean et al.](https://arxiv.org/abs/2502.02013)
motivate testing intermediate representations, not this use of a fixed
sparse decoder. Intermediate alignment can also be meaningless under
rotations of the hidden states. Hence the no-depth control below.

## Fixed population and features

Use only the L2.70 531 informative Bengali TRAIN FIT questions, their
5,113 human preferences and the 3,530 unique retained passage IDs.
Require t7011 and t7013 and both student parents to match by digest.
Use t7011 normalized FP32 vectors and the same 768-character document
prefix. Compute cross scores offline by FP64 dot and replay both sets of
judged edges. No other passage is a distillation opponent. In the bank
for each question exclude all its retained judgments. Select the first
32 remaining documents by original Hybrid, ties by bank row. Match all
arms on this set; no teacher mining and no new labels. The selected 32
can include relevant documents or related passages. This conditioned
bank need not represent the full corpus.

Reuse mSlideOn Q64/D192 and its frozen BM25 calibration. All inputs at
inference end at query encoding: no result feedback. At the end of
block 11 of 22, apply the model's final norm and its existing token
projections. Compare that view and the projected final token vectors
against each retained atom's normalized direction W_enc.T @ lift.weight
in the 128-dimensional space. Use all nonpadding positions, including
markers. These are cosine diagnostics, not a reconstruction of the SAE
nonlinearity or necessarily its exact winning token. Evaluate only the
original keys. Capture intermediate and final state in one backbone pass.

For each key let u be its final token affinity vector and v its middle
one; let t be the first maximum of u. Use final features log original
weight, max, mean and population SD of u; depth features v[t], max,
mean and population SD of v, u[t]-v[t], max(v)-v[t], and cosine of
the two projected token vectors at t. Transform each column within the
query by subtracting its mean and dividing by its largest absolute
centered value (constant -> zero). Center once more under the original
query weights and divide by two. These features are bounded by one.
There is no lookup of language, question, document or key identity in
the learned head. No change of posting support or lexical weights.

## Training

One multiplier 1 + x dot beta per retained semantic key, with
||beta||_2 <= 0.5 / sqrt(p), p=11, implies weights in [0.5,1.5] times
original and unchanged semantic L1 mass. Keep p=11 also in the ablation.
Compute in float64. The score H + A beta is linear in beta: every row of
A is the sum of key features weighted by their original query-document
contributions. Let s be the RMS unmodified Hybrid score on the 32, times
0.1. Abort on nonpositive s. Use question-mean logistic loss on all
strict human pairs with gaps divided by s. The auxiliary loss per
question on the 32 is

    mean((center((H + A beta) / s) - z(D))^2) / 2

where z(D) standardizes the true query's teacher similarities over those
32 by population SD. This is a quarter of the mean squared pair-margin
error over independent draws with replacement: E[(e_i-e_j)^2] =
2 Var(e). No pressure on the absolute score of an unjudged item relative
to a judged one. Shared weights can still affect that gap.

Use one unit of each loss plus 0.5 ||beta||^2. Compare:

- Depth, sole candidate, uses all features and the true teacher.
- Final zeros all seven depth features with the same training objective.
- Human removes only the auxiliary term.
- Wrong replaces D by the existing length-matched wrong-query score
  on the very same 32 passages, independently standardized.
- Hybrid, Semantic and Lexical are frozen baselines.

Solve the convex problem by projected gradient with a fixed upper
curvature bound: maximum eigenvalue of the logistic Hessian bound
(1/4 per pair) plus exact auxiliary and ridge Hessians. Stop on a
projected gradient mapping norm <=1e-7 or fail at 20,000 iterations.
Test derivatives, projection, pair identity, invariants and direct
compiled scores. Retain all fits and diagnostics. No parameter selection.

## Promotion and one-use target

Before obtaining any target data, require Depth to reduce both its
source human loss and true auxiliary loss relative to Hybrid, and
true auxiliary loss relative to Wrong. Fail closed on mismatch. Only
a qualifying fit may advance to a separate full-retrieval pilot on
all 1,169 MIRACL Hindi TRAIN queries and 506,264 passages (public
metadata only so far); lock the reader and evaluation before fetching.
No evaluation on Bengali readout or previously sealed data. No training
on Hindi. This would be cross-language transfer within MIRACL, **not**
proof of independent domain generalization. Isolate exact normalized
cross-source query overlaps and fail for a review rather than dropping
individual examples. Use same tokenizer policy, BM25 implementation
and Bengali lexical coefficient for all target arms.

Predeclare paired normalized-query cluster bootstrap, seed 27301,
4,096 draws. Full collection nDCG@10 including zero if no positives;
R@100, expected ties, positive scores only. Require nDCG gain >=.005
vs Hybrid and Semantic, >=.002 vs Human, Wrong and Final, all five
lower bounds >0, recall lower bounds >=-.002 vs the same five.
Require unchanged per-query posting visits vs Hybrid for every trained
arm. Report cost of feature extraction separately. No claim of cost
reduction. A pass licenses a new domain test. Failure retires this
combination, not all intermediate-layer supervision.
