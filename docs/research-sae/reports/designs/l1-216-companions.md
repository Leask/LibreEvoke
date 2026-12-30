# L1.216: learning from target reversals with source-only companions

Change supervision unit after L1.215. Use the shared pairs directly
as TRAIN targets on one market, not the private comparisons. Train ES
and evaluate JP, then swap. These are symmetric development checks
on familiar data, not independent test panels. No new grades. Never
use private documents for any features. No BM25 or full-list claim.

For each Q64 slot collect three midranks within the query: native
weight, occurrence count in source questions and, given occurrence,
the fraction of the other 63 slots also present in those questions.
Shrink this last mean with one zero pseudo-observation. On training
rows remove both questions of that episode from these statistics;
at evaluation the entire source is available. No use of the evaluation
population, opposing query, product or grade at encode time. Subtract
each column's weighted mean, divide by sqrt(3), then train L1.205's
three-parameter bilateral objective with its original limits, steps
and ridge on the original target score scale divided by the RMS of
paired margin sums.

Controls: train without companions (zero last column), with only the
L1.203 native-strength polynomial basis, with orientation-neutral
labels, and with exactly half the paired orientations reversed per
market using seed 121601. Check full reflection and no change.
For every nonzero arm convert predicted relative per-slot displacement
to a priority, breaking ties by ID. Spend 2.5% of original query mass
rounded down to grid units in each direction, capped at half the total
available capacity excluding the largest slot. This guarantees no
slot is used on both ends, exact matched costs, and a cap independent
of any label or competing arm. Do not use evaluation budget statistics.
Record any zero-priority rows and ties at the two endpoints.

First use 32 episodes per market end-to-end. Require exact replay
before training on the full rosters. Score W and P, repairs, losses,
and private strict side wins as a separate retention diagnostic.
Require strict W and P improvement over all controls in each direction
and no decline in private accuracy vs identity. This is not the full
ordinary-retention gate or a claim about production query overhead.
Do not use the two market results to select which direction to ship.
