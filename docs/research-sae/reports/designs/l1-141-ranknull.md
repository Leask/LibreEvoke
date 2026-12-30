# L1.141: preference information beyond the incumbent rank pair

L1.137 used human winner-minus-loser contrasts. L1.139 shows that the
incumbent already wins nearly nine in ten sampled comparisons. A mean
direction that reproduces correct incumbent answers may transfer even
when nothing about which errors to correct transfers.

Use exactly the two L1.135 pairs for each of the same 256 questions per
bank. Recheck all selection digests. Obtain eight ranks exclusively from
the unaugmented L1.139 soft arm with the actual document head per fold,
breaking score ties by roster order. Never condition on an injected
model. Record tie counts. Work in the L1.137 orthonormal basis, fitted
only on historical TRAIN, and reproduce all original cross dots.

Orient features higher-ranked minus lower-ranked and use y = +1 when
humans agree with that ordering and -1 otherwise. Let c be the exact
unordered pair of ranks, among 28 cells. Split the original bank mean
into predictable E[mean(y|c) x] and residual E[(y-mean(y|c)) x].
Compare A and B by all four dot products; no assumption of orthogonality
between the bank-mean terms. Also measure the direct rank imitation mean
E[x]. This is not a per-query normalized training loss.

Hold cell correction counts exactly fixed when permuting signs within
cells (4095 draws, seed 114101, independent per bank). Use the higher
empirical 95th percentile of residual cross dots descriptively. Cells
can share questions: do not assign p-values. Separately delete one
whole question and recompute the stratum means on that side, checking
against full recomputation. Report the smallest cross dot under either
deletion and the squared norm minus the delete-query jackknife variance
trace for each bank. The latter is a stability diagnostic, not an
unbiased estimator. Verify singleton and uniform cells contribute zero.

Require both adjusted norms and the minimum deletion dot positive, and
the residual cross dot above the permutation reference on every fold,
specifically for the eight relative cell coordinates. Only then test a
rank-conditional correction loss. Otherwise stop using unconditional
orientation alignment as justification to scale up; quantify the supply
of independent corrections and seek a different source of discrimination.
No tuning of cells, no new holdout, scoring or training. Archive training
coordinate arrays only, with no text or identifiers.
