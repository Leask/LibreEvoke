# L1.138: constrain aggregate margin motion, not the supervision dose

Use the two disjoint L1.135 banks, 256 queries each, two comparisons
per query. Keep the L1.136 true, even and reverse supplements. Replay
all 13 previous arms by coefficients; fit only their six new counterparts
(three orientations per source). The two candidates are guarded TRUE A
and B. Never select between banks. Use historical FIT only.

In each training fold, let T be historical ordinary comparison differences
of the ten L1.137 columns and W the historical component-balanced weights.
Let H contain the first two training-orthonormal directions in score space
(total, then semantic conditional on total). Anchor c0 at the saved L1.124
soft grid. Require H' W T[:,1:] (c - c0) = 0 for the nine grid ratios c.
These are two linear equalities in the ten raw solver weights after
multiplying by the positive lexical gain. Preserve the original objective,
scale, bounds and penalty. Check unguarded optimization against the saved
L1.136 fit before using its guarded result. Track active bounds and the
size of the realized step, including the possibility of no adjustment.

Compare TRAIN margin changes vs the anchored coefficients on:
(1) continuous grid, (2) grid-only FP16 and (3) actual FP16 with the
frozen L1.68 head. Measure RMS and the fraction of RMS in the two
protected directions, zero for a zero step. Only (1) is constrained.
Report whether movement is above the actual FP16-only rounding residual
and the maximum leakage; do not describe post-encoding invariance as exact.
No higher-precision scoring substitutes for real FP16 held rankings.

Require strict W and P superiority on totals, component and linked means
in all and outside fold 0 versus the lexical baseline, hard grids with
and without context, soft baseline, recycling, all same-bank unguarded
controls (including true and sign shuffle), and guarded even and reversed.
Require retention of ordinary and agreement vs L1.50 on all six measures
per task. Both banks must pass. Smoke on fold 1 then all folds. Same
training data and posting support, no cost or independent validation
claim. If ineffective, do not tune tolerances, thresholds or loss doses.
