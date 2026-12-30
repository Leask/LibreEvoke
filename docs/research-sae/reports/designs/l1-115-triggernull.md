# L1.115: is the opportunity gate better than fewer actions?

Post-hoc mechanism falsification on historical FIT. No new student,
new panel, serving decision or release. Use L1.114 data, smoke 1
then all five folds, and reproduce allmix, replay and base.

Fix the full-gradient positive maximum action distribution of L1.109
for each query-source half before evaluating the opposite target.
An opportunity means both reachable and unreachable comparisons in
the source (k > 0). Eligible units have an actual positive maximum
and at least one scored opposite-half side, as in L1.114. Do not
use any target feedback to pick a direction or set the gate.

Compute exact means under uniform activation without replacement
among eligible units, preserving the observed number of active units:
within fold by source half; then also log2 source comparison count;
then also log2 legal move count; then also power-of-two bands for
expected training DF savings (zero separate). Finally shuffle within
query only, retaining each query's total across its two halves. This
last placebo does not also condition on source half. Retain inactive
and singleton strata, report movable mass and expected train/held DF.
The last two controls need not match DF exactly. Count rankings under
the correct negative dependence of two distinct units in a stratum,
not by multiplying their marginal scores or activation probabilities.

Require gated W and P above base and every equal-count placebo pooled
and by component; pooled also both above base and each placebo outside
fold 0. Require ordinary and agreement wins not below base pooled or
component and no higher DF vs base. Also show trade-offs vs unrestricted.
No post-hoc subset will rescue a failure. This tests specificity, not a
significance guarantee or independent validation. Do not train a gate
based on an unsupported source statistic.
