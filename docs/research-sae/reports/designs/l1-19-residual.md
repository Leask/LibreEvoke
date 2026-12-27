# L1.19: should a challenger overturn the proposal?

## Before scoring

ESCI US small train FIT, same queries and frozen Q64/D384, coefficient and
product-family proxy as L1.18. No CAL, HOLD, test, WANDS, index changes or
inference-time reranking. Parent main 335f057f. Two new schedules 11900..07
and 11920..27, each with 28 outer folds per seed. All decisions in both
batches are sealed before replay. These are paired resplits of the same
14,987 strict dual questions, not independent replications on new data.

Fix both endpoints, legal full mass and eligibility (A1 proposal and at
least one A2 comparison). Retain the A1 sign unless A2 strictly prefers
the opposite on comparisons where the two signs differ. Unknown, ties
and absent exposure are not negative labels. Keeping the A1 sign is NOT
the same action as freezing the query. No changes to activation or dose.

## Estimator

T supplies the residual (opposite wins minus A1 wins) / sensitive count,
undefined when that count is zero. Train a ridge correction on all
eligible, sensitive T rows; A2 disagreement and its reliability are
features, not requirements for T supervision. Encode A1 and A2 sensitive
votes, near-boundary slopes, pair strength, and votes discounted by the
larger endpoint family frequency to limit repeated opponents. Use six
permutations of the three non-B roles within each fold as augmentation;
each query contributes total weight one across usable views. Withhold
the entire linked query block for every view (five folds). Fit scales
and intercept on training rows only, penalty 0.10 times total weight.
Only a strictly positive predicted gain reverses a challenge. No
optimization of a threshold or a reversal quota on B.

Controls: no reversal, all challenges, one training view, challenge-only
training (abstain below ten distinct queries), permuted training targets
within view and challenge class, and a local rule requiring support for
reversal from two family-disjoint sensitive comparisons and a positive
discounted balance. Report the opportunity count separately from successes.
For the primary rule, also compute exact expected random reversal at the
same query count per fold, mass, B appearance count and eligibility, then
the stricter version within challenges only. Match separately for ordinary
and dual outcomes, using only B exposure IDs. Retain singletons. A sign
is assigned per query, without replacement even across coupled sides.

## Endpoints and decision

Ordinary excludes every product pair ever used for reversal, either order.
Measure accuracy conditional on eligible sign-sensitive comparisons on
a fixed denominator. For dual questions both sides must strictly win;
keep all questions including unchanged ones. Use paired means within
original query components pooled across repetitions. Compute 4,000
paired percentile resamples of components and separately of linked
clusters (cluster means equally weighted), show largest-cluster removal,
pooled rescue and damage and per-seed outcomes. Intervals describe split
and component sensitivity, not independent training trials.

Require in BOTH batches:

1. On ordinary sensitive comparisons lower 95% endpoint above -0.50
   percentage points in both component and linked estimates and pooled
   point loss no worse than 0.50 pp versus A1. This is a research
   tolerance (well below L1.18's 2-3 pp macro loss), not exact equality.
2. On dual, positive lower endpoints against A1 and both matched controls,
   positive pooled and leave-largest-out deltas, and wins against A1 in
   at least six of eight schedules. Require positive component and pooled
   deltas against both all-challenge and label-shuffle controls.
3. No promotion on exploratory arms. Even passing is not evidence of
   new-query generalization, full retrieval improvement or release readiness.

For diagnosis count strict rescues, damage and unchanged outcomes. Compare
a hindsight oracle allowing either sign per side to the one restricted
to challenges, and split the latter into one-side versus joint-only
rescues. Neither oracle is executable. Also count how many eligible
corrections have ordinary evidence in B and how often preserving each
query's ordinary net wins would rule out a dual rescue. B diagnostics
never supply training features or a new action.
