# L1.188: is there enough independent residual supervision?

Historical FIT, TRAIN complements only. Pilot the smallest complement
(hold out fold 0), then replay all five; never add their counts.
Reconstruct the L1.182 eligible head A on each complement. B selects
the best slot satisfying all eight signs before maximization instead
of after. Require B exactly retains all actions of A. One additional
binary choice is available for a previously idle product only. No
postings, queries, magnitudes or sign choices are added to the budget.

1. Compute the optimistic W gain ceiling with inconsistent per-row
   decisions between A and B. This is not an achievable score.
2. For every originally strictly correct side in all three tasks,
   ban each unilateral change that would tie or reverse that side.
   Of the remaining proposals, drop both endpoints of any joint
   conflict. This is deliberately conservative. Verify all subsets
   preserve every such side by checking the worst pair of scores.
3. A positive item must supply a new W alone and still win when the
   other endpoint also takes its surviving change. Verify switching
   just those products in the actual index representation. Count the
   union of guaranteed wins, distinct items, linked groups and the
   largest group, not just the number of associated judgments.
4. Record all-on and protected all-on results. Compare against
   the A incumbent, not live. No fitting a new selector unless
   each complement has at least ten linked groups with guaranteed
   gains and no group accounts for more than half the gains.
   Otherwise stop learning this binary gate. If the unconstrained
   ceiling itself has narrow coverage, revisit proposal generation;
   if most gains disappear with retention, measure margin dependence.

No new validation, hyperparameter search or production changes.
