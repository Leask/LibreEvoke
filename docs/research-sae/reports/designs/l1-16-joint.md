# L1.16: joint atom moves under equal transport

Parent [L1.15](../l1-15-exchange.zh.md), commit 7181e7c9. Fixed before
selection. FIT only, same frozen SlideOn Q64, D384 and BM25. No CAL,
HOLD, ESCI test or WANDS. Test the teacher on other product families
for known questions. This is not new-query inference or full retrieval.

## Exact-amount primary comparison

Mass is half the L1 change AFTER FP16. For each query compute a common
binary grid at least as coarse as any coordinate at 125% strength.
Allow each slot to move either way by up to 25%, stopping before
crossing its next exponent boundary (exact boundary allowed).
Take the eighth largest symmetric capacity, round down to four grid
units, and choose the eight strongest compatible slots. Preflight:
the plain second-largest cap would leave 630/2164 queries without
two slots supporting both signs; that would bias an equal-amount test.

Compare k=1,2,4 disjoint pairs. Every active arm transfers exactly M,
each pair M/k, no shared endpoints. Verify FP16, support, box, budget
and action mask. Peak displacement is M/k, L2 is M sqrt(2/k):
the primary contrast measures spreading at fixed L1, not fixed L2.
There are 56, 420 and 70 distinct signed directions. Sample exactly
56 per arm in opposite pairs, without replacement, before observing
A. Resample per assignment. On a query with no A pair within M times
the range of its posting differences, all fixed arms stay frozen.
Such rows remain in every B denominator.

Choose the whole action on A by maximum strict pair net gain, then
least damage, then largest linear margin improvement across individually
reachable A pairs (normalize each posting difference by its range).
Controls: optimize only that additive tie-breaker on the same 56
four-pair candidates; rerun four-pair selection with a cyclic derangement
of slot responses while preserving the base gap; use a random four-pair
direction. Also record requiring positive net without damage and
requiring two disjoint product-family witnesses. These gates are not
matched on realized mass; they do not replace the primary test.

## Separating access to slots and unused capacity

- Allow any of 64 compatible slots for M/k and use the additive rule to
  pick the top and bottom k distinct slots. Same activation and realized
  mass, different feasible sets. Not evidence of synergy by itself.
- Allow the L1.15 second-largest theoretical cap, rounded down to the
  common grid. Greedily add up to 1, 2 or 4 disjoint transfers of maximal
  positive linear value under remaining capacity. Later moves cannot
  change earlier ones. This cap-only comparison can move more mass;
  report it separately. Score no action in all regimes.

## Stop and interpretation

Eight new L1.15 assignments 11600..11607, six folds per assignment.
Persist A choices before B evaluation. All 14,987 reversals every
assignment. Strict joint win; equal weight to original components
over all repetitions, 4,000 paired resamples and linked sensitivity.
Also report raw win/loss counts, uniform-reversal effect and per-seed
consistency. Repetitions are not independent corpora.

Advance only if four-pair joint beats both frozen and one-pair by at
least 0.25 percentage points, lower paired endpoints vs both and
additive and permuted controls are positive, at least six assignments
beat one-pair, and pooled net beats both one-pair and frozen.
If not, separate geometric headroom from failure of transfer. Do not
train a student on failed gates, tune on B, or present an oracle as
a proposed runtime. Any follow-up must be distinguished from this test.
