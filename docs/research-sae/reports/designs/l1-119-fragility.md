# L1.119: conditional fragility of the exact decision

Use only the training panels of each historical FIT fold, no new outer
scores. Recreate L1.118 real-cell words with frozen upstream heads and
check the originally selected word, feasibility counts and deltas.
Do not activate any policy on a held example. Fold 1 smoke before full.

Count policies with strictly positive pooled W, pooled P, both, both
macro criteria, all six reversal criteria and all twelve conditions.
For each single criterion report how many become eligible when that
criterion alone is removed. Report maxima for each margin separately.

Omit the contribution of one linked group at a time across all tasks,
renormalizing pooled, component and linked objectives separately.
Reapply L1.118 including its abstention. Count decision changes, losses
of feasibility or strict advantage for the original non-abstaining word,
number of policies satisfying all conditions in full and every deletion,
and impact of the link with most reversal examples. No group is dropped
from the actual data. Upstream coefficients still reflect all training
products. This is a conditional sensitivity test, not nested validation
or a confidence bound.

If conditional instability is widespread, assess the feasibility of
requiring robustness, not finer weights. If decisions are stable in
most omissions yet transfer fails, examine shared upstream fit vs
out-of-fold supervision instead of further optimizing in-sample ranks.
