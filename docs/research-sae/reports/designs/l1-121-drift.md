# L1.121: do cells still denote the same intervention?

FIT diagnostic only. No policy search or new ranking evaluation.
For outer i compare its original four-block heads with each of four
three-block heads excluding i,j from L1.120. Both must have excluded
all of i. Evaluate on identical i rows. Smoke i=1 first. Recompute bands
from their respective training products. Retain Q64, D384, FP16, same
hit positions. Do not use preference directions or grades in the metric.

Measure fraction of all target document slots and original q*d hit mass
changing cell, DF bucket and activation bucket, respectively. For each
fixed query-document key, the nine interventions are the actual sparse
score changes switching one entire cell from D to S. Verify sum against
independent FP16 endpoint dot products. Report cosine, relative RMS drift
(sqrt total squared change / original RMS in matching units), and the
share of original absolute action mass whose new action has opposite
sign or vanishes. Zero slots never count as a sign reversal.

Cross three factors: cell map (including centering groups), nine
multipliers and context head (both endpoints). Average the vector
increments over all six orders. Project each contribution onto the full
difference; signed shares sum to one and need not be positive. Also
report how much the discrepancy shrinks or grows if only the cell map
is frozen. Repeat on differences between the two sides of ordinary,
reversal and agreement comparisons flattened without direction. The
comparison identities still come from historical judgments.

Pool additive energies, not averages of ratios. Report by target and
separately for dropping block 0 vs another block on targets 1-4.
No independence claim. If changing cell definitions dominates both
reversal and agreement margin drift (share above half and fixing map
reduces squared discrepancy by at least half), examine stationary
features. Otherwise do not fix thresholds to solve learned-head drift.
A stable intervention would not establish ranking gains.
