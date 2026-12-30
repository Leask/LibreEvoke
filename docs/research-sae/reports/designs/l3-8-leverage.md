# L3.8a | Does a costly query key defend a rank?

Before implementation, 2026-12-29 UTC. Offline instrument and synthetic
falsification only. No new arm, real topic, validation panel or GPU work.
Do not modify the locked 47-way comparison. Do not select on exposed topics.

## Question and alternatives

For one fixed hybrid query, delete exactly one nonnegative contribution
column, leaving all other weights, lexical scale and corpus order fixed.
This is an intervention on an active query key, not on the learned document
dictionary. A decrease in logical work does not imply fewer documents
touched. A zero ranking change does not imply zero competition: a target
may lose its own evidence while its rivals lose theirs.

Use the existing linear grades 0..3, useful threshold 2, uniform tie
expectation, positive-score eligibility, nDCG@10 and Recall@100. For each
judged row, let V(i,j) be its normalized contribution with its own score
from state i and every other score from state j (0 original, 1 omission).
Self loss and rival relief are respectively

    L = ((V00 - V10) + (V01 - V11)) / 2
    R = ((V01 - V00) + (V11 - V10)) / 2

Both must be nonnegative and the net change must equal R - L. Exclude the
target itself before counting strict wins and ties. Count physical support
loss separately for every row and useful row; do not impute negative labels
to unjudged competitors. These are separate target interventions, not a
joint ranking of all targets at once. They need not add across deleted keys.

## Test before use

- Compare each omission against independent exhaustive chronological
  binary64 replay and existing graded evaluation. Independently insert
  targets into mixed fields on small cases. Absolute tolerance 1e-12 on
  metrics, exact eligibility, support and work counts. Never subtract
  a rounded contribution from a final score to obtain another ranking.
- Exercise ties crossing both cutoffs, zero eligible hits, zero DF,
  equal cost with opposite impact, a cancellation, a newcomer outside
  the original first 200 and a single-ULP tie error. Include randomized
  columns, permuted judgments and a joint omission counterexample.
- Bound the search by the kth surviving witness score only for fixed
  nonnegative summands with unchanged addition order. Include *all*
  rows at equality; fall back to every eligible row if necessary.
- Then one reproducible synthetic shape: 2,303,643 rows, 64 semantic
  and six lexical-shaped columns, seed 3801. Compare all 70 deletions
  with exhaustive evaluation. Report time and memory separately; 120 s
  and 3 GiB are local feasibility targets, not a latency claim. A parity
  failure blocks use even if fast. No extrapolation of synthetic quality.

## What could justify a follow-up?

A separate preregistration on permitted TRAIN only, after the main comparison,
would need to measure transfer to disjoint queries and families. Compare
retention, deletion, and replacement at matched *realized* query posting
work for the latter two. Check both ranking and recall against retention.
Report changes to candidate eligibility, high-cost concentration, mean and
p95 visits and distinct documents. A label-aware oracle can bound headroom,
not serve online. No new DF cutoff or new policy is justified by this test.

Related: [earlier single and joint actions](../l3-0-query-actions.zh.md),
[lexical witnesses](../l3-0-witness.zh.md),
[budget decomposition](../l2-77a-budget.zh.md).
