# L1.12: what does an atom tell the query encoder?

Exploratory after L1.11, not blind. Freeze before fitting. Read the L1.11
Q64/D384 pool, frozen alpha, head and splits. Never open HOLD, external or
WANDS scores in this screen. Documents, support and postings work are fixed.
The query encoder consumes only query-side information and a frozen table.
No reranking or inference-time access to the competitor or qrels.

## Interventions

Read unit columns of the verified SlideOn head.W_enc, not decoder weights.
Three paired seeds 41/43/47. The query head adds a shared source-token
logit and a within-token zero-mean residual logit before bounded tanh.
Output multipliers are in [0.75, 1.25], then quantized to FP16. Every
arm has the same parameter layout. Include source context and existing
strength/statistics. Additional features are a fixed 48-coordinate random
projection of a unit vector and four similarities to query atoms (same or
other origin, unweighted or strength-weighted, self excluded).

- T: token-only, block residual.
- B: no identity, keep residual with extra inputs zero.
- I: stable random unit ID in 768 dimensions.
- S: fixed permutation of normalized columns within FIT query occurrence
  bins and raw column norm bins. No fixed points except singleton strata.
- G: real atom directions including query similarities (primary).
- V: real projected direction only, no similarity channels.

## Targets and controls

One bounded update per FIT query, shared across every competing product.
Teacher minimizes the per-query mean of squared hinge shortfalls, plus
0.01 times squared update norm. Divide each constraint by the L2 norm of
its contribution row. Protect correct rows up to a rounding cushion plus 0.02 row norms, seek
the cushion on wrong rows only in independently repairable rectangles.
Strict convexity selects one minimum; use projected accelerated iterations,
check fixed-point residual, and compare regularization 0.02 on FIT only.
Require more than 5 points joint headroom on FIT before fitting. Teacher
is not a baseline for deployment; no CAL teacher.

Two separately reported objectives with identical heads, seeds and steps:
M (primary), mimic minimum-cost multiplier changes (absolute contribution weights normalized per side);
H, directly train on hinge shortfalls and movement penalty. Equal component,
then rectangle, then side weight. AdamW 128 full batches at 0.003; no
checkpoint selection or coefficient sweep. Include a matched radial projection
of G. Record ClearML offline. Check per-seed scores, paired/component 95%
bootstrap intervals (4000 draws), original wins lost, and strict net fixes.

## Gate

Only M/G can advance. Require >=0.005 absolute joint gain on CAL and
positive paired lower endpoints vs base, B, I, S and radial. Strict agreement
net must be positive. No semantic claim on a secondary win. Diagnose
low exposure (at least half absolute contribution mass from FIT query
frequency <=12), versus the rest, including unseen mass, without tuning.
Do not promote from these data. A pass warrants fresh independent data.
Stop a failing route here and report the bottleneck, not a new test sweep.
