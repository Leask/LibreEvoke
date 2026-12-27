# L1.20 exploratory acquisition follow-up

Frozen after the primary transfer audit. Same judged FIT population,
new family schedules 12040..47 and 12060..67. No new labels or changes
to the fitted models. We simulate annotation availability conditional
on an already judged pool of strict comparisons. No sampling by B
outcomes. The unit is a query in a fold, not a unique annotation across
folds. This does not estimate production prevalence.

Use the original A1 move, A2 silent eligibility, T for acquisition and B
for independent transfer. Each eligible query with a T comparison can
reveal at most one T preference, only after selection. All acquisition
statistics use unordered differences or magnitudes, invariant to
reversing the unknown T preference. When the score gap g and directional
shift d are available, |d|>|g| is a pre-label crossing test. Discard
equality as ambiguous for strict preferences. This identifies an
informative comparison, NOT which direction is right.

1. Before observing candidate scores, prioritize one fifth of query
   slots by total absolute A2 continuous response divided by A2 pair
   count. Break ties fractionally. Compare to the same expected budget
   within fold, mass, log2 A2 count and log2 T candidate count bins.
   Also compare mean absolute slope / span. Yield is expected strict
   crossing on one uniform T candidate, or availability of any such
   candidate when a full score screen is possible.
2. Given all T candidate scores, compare uniform T selection, minimum
   absolute gap, and largest positive crossing slack |d|-|g|, up to
   one label per query. Count opportunities without labels, not the
   prospective cost of finding a usable judged pair. Verify exact gain
   against retrieved strict preferences after selection. Use canonical
   unordered product IDs for deterministic selection within ties.
3. As a diagnostic only, follow the selected T sign on B whenever an
   informative pair was found; separately require agreeing A2 continuous
   evidence. Score all ordinary sensitive comparisons and full dual
   joint results, including unchanged questions. Keep T labels and B
   disjoint by family. Collapse repeated appearances into query components
   and report linked-cluster paired intervals. No promotion from this
   exploratory screen; do not add a deployment-time reranker.
