# L1.137: does orientation survive removal of shared gain?

Diagnostic only. Do not fit a ranker or evaluate held-out predictions.
Replay the historical FIT identity checks, then restrict every metric fit
to TRAIN ordinary comparisons (same fold exclusion, component balancing,
lexical coefficients and DF reference as L1.135). Verify the two original
256-query rosters, two disjoint pairs per query and the corresponding
half-reversed signs by digest. Do not open confirmation panels.

Use an uncentered second moment because zero margin is a tie. In the
historical training metric, orthonormalize the total margin first and
the uniform semantic margin second. Regress each of the nine semantic
margin cells on these two columns and whiten the eight residual degrees
of freedom. Require ranks 2 and 8 at a relative eigenvalue cutoff 1e-10
and verify the joint moment against identity. Never whiten by source.

For each subspace (total, semantic conditional on total, relative cells),
average the two directed differences within each query, yielding x_i.
Report the dot product between the two bank means and, in each bank,
the mean dot product over all ordered i != j. The latter removes the
self term, not all dependence. Also report the cross dot after removing
the most influential single question from either side. Check that the
three contributions sum to the full dot in the inverse training metric.

Use 4095 independent whole-query sign flips with seed 113701 on each
side for a descriptive reference (same draws on all folds and spaces).
Compare the cross dot against the higher empirical 95% quantile and
the exact L1.135 half-reversed control. This is not a calibrated p-value.
A direction merits further intervention only if both off-diagonal means
and the worst leave-one cross dot are positive, and the cross dot beats
both references on every fold. Fold 1 smoke must reproduce exactly;
the five transforms reuse samples and are not independent trials.
If relative cells fail, redirect effort to contrasts cancelling
product-level appeal, not to another dose scan. If they pass, test
a scale-protected intervention separately before making any rank claim.
