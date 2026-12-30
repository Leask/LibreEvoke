# L1.302: refit the small difference, not just rescore fixed predictions

Use exactly L1.301 TRAIN data and features. Hold the other market's
ranked lists and reversal episodes fixed. Each source: unresampled
reference, then 128 equally weighted bootstrap fits. Draw 2048 query
IDs with replacement, carrying both sides and all their pairs.
Recompute the calibration, excluding all copies of a query together.
The denominator adds two only once. Never draw independent pairs.
Use the same counts in R (residual), H (human), C (calibrated).
Fixed ridge .01, no per-target normalization or per-draw selection.
No new splits, new labels, student inputs or test panels.

Pilot: full sufficient statistics, 4 fits plus reference, first
32 target queries and 16 target episodes. Full replay checks prefix
including predictions, and original coefficients, actions and values.
Keep all fitted coefficients, resample counts and per-case results.
For each fit, rank every product on the existing hybrid scales, and
measure dual wins, net and private retention across the same four
cells. Report across-draw 5th/50th/95th percentiles and positive
counts. Report target prediction cosines with each original student
and the size of R relative to H before the fixed movement budget.

Require on each transfer at least 90% of source draws to beat H,
C and no movement in mean nDCG simultaneously, and at least 80%
jointly for this plus no mean strict accuracy loss to base, more
dual wins and net than base and no private loss. These fractions
are stability diagnostics conditional on historical queries, NOT
independent replications, confidence of release or a way to waive
L1.301. On failure do not scale this seven-feature fit or select a
bootstrap student. Distinguish unstable subtraction from a stable
misalignment of objectives.
