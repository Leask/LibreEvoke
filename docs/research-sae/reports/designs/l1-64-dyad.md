# L1.64: both decisions inside the same intent pair

FIT only. The descriptive L1.48 oracle subtracts common query terms.
Instead, keep inference identical to L1.50, with the same ten trainable
document role weights and one nuisance scale. No competitor query,
slate, labels, teacher or reranker at inference.

Use the actual two human winners for each aligned dyad and distinct
product families. Recover agreements by intersecting ordinary strict
winner-first comparisons on both queries of each reversal dyad.
Require the same two product IDs and the same winner. This is an
overlapping diagnostic subset of ordinary, NOT additional labels.
Preflight found 1,359 mixed dyads and 13,900 agreements. Keep all
14,987 dual questions in evaluation, including non-mixed dyads.
Do not create any pseudo-negatives, change blocks or open any new panel.

Within training blocks put half the mass on the usual component-balanced
ordinary loss. Split the remainder equally between reversals and agreements,
with uniform mixed dyad mass per task. For two oriented margins x,y
use log(1+exp(-x)+exp(-y)). The control uses 2/3 times the sum of
both logistic losses so the slope at zero is identical. A second control
cyclically re-pairs right sides within dyad and task without changing
marginal labels or weights. Singleton groups are fixed points. Normalize
all by ordinary training RMS. Keep L1.50 regularization and constraints.
Run reversal-only and agreement-only (half each with ordinary) to
identify tradeoffs. Replay L1.50, frozen, and L1.50 joint training.

Run block 1 smoke then all historical FIT folds. Count strict joint wins
on both types, net orientations on dual and ordinary wins. Report component
and pooled results, linked sensitivity. To advance require higher dual
component and pooled wins and net than L1.50, both matched controls and
frozen, nonnegative linked win change, and no loss of component or pooled
ordinary and agreement versus L1.50. These are development screens only.
If it fails, inspect whether same inputs even permit both labels instead
of varying the weighting.
