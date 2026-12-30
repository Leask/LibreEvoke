# L1.155: train the pre-head on realized boundary utility

Historical FIT and the same five splits only. Keep L1.154 paired
zero, fold-specific document strengths, lexical scores, training-only
centering, rank one and step size. No teachers or rerankers. Compare
against saved held L1.153 and L1.154 scores and the L1.153 controls.

## Target

Select ranks 57..72 after token top-32, pooling, gate and FP16, before
the real Q64 cut. Deactivate the target if fewer than 72 positive
atoms are available. For training queries only, evaluate every one of
8 x 8 replacements using original strengths, including the entering
atom's actual document value. Recompute both scores for the changed
query; hold the other intent fixed. The signed label U(q,i,j) is the
average change in ordinary W, opposing W, opposing P and agreeing W.
Use the mean of row and linked weights of each task, over the full
training complement. No credit for reducing a gap without a flip.
Count absolute net utility at most 1e-15 as zero for roundoff.
A zero-action anchor has utility zero.

As a training-only diagnostic, simultaneously take the best strictly
positive exchange per training query (first in row-major order on
ties), verify by sparse rescoring and measure the realized joint
effect. This is not deployable. Compare label availability, not
training utility sums as if actions were independent.

## One step

Use the derivative of sum U_ij sigmoid((a_j-a_i)/tau) with respect
to the 16 amplitudes, treating U and tau as constants. Fix tau to
one quarter of the 16-slot span with a floor of 1% of the 64th
strength. This bounded surrogate represents a sum of comparisons,
not a probability distribution on feasible swaps. Its input force
sums to zero per query. Backpropagate it through the current head,
fit a centered rank-one adapter by L1.154, and reselect at both cuts.
Shuffle the outgoing and incoming axes independently per query with
seed 115501, preserving the full utility multiset per query; retrain
at the same step and rank. Compare the negative step and both pinned
selection diagnostics. Count actual boundary movements. Measure
training W/P and check separately whether the surrogate increases on
the original 16 identities after the real intervention. Neither
quantity substitutes for held performance.

## Decision

Only the finite-utility student is eligible. Keep both L1.153 screens
including traffic, require strict opposing W/P superiority also over
the uncentered and centered adapters. A training direction which
does not realize the available training gains calls for a transfer
or capacity audit, not a held-out sweep. Run fold 1 first and verify
its replay. Preserve the L1.22 lock; no production changes.
