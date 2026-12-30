# L1.271: missing evidence versus a zero label

L1.270 TRAIN only. Fix projection, H, B, scaling (including silent
queries), original sample denominator, regularizer and action set.
No new data, changes in support, split, serving path or US FIT or
L1.22 access. No promotion from diagnostics.

On a query with H exactly zero, d* is zero in the convex hull and
the SPO+ term of L1.270 becomes twice the support function at the
prediction. This is a penalty, not an absent observation. Compare:
skip exactly those rows in the loss, retain that penalty, and use
B with the identical H-based skip mask. No threshold on magnitude.
Keep H/B ridge, strength and negative, unchanged, mirror, and fair.
Count silent cases, count those with strict cross-grade pairs on
a teacher half and report the penalty of the masked fit on silent
rows. Exclude no rows from scoring.

Use the same pairwise exchange dual update per arm with all legal
caps. 32 queries, then exact replay before 2,048 per market. Same
number of support calls for all three: at most 256. Retain lowest
training primal per column including zero throughout. Stop early
only if gaps to the current dual are <=25% of achieved decline from
the zero objective for all arms with STRICTLY positive decline.
Record zero, primal, lower bound and relative gaps. If a column
cannot beat zero, identify it and use raw as fallback; this is
not evidence for a learned allocation. Also use raw for any
constant rounded prediction, recording fallback counts.

For attribution require the masked fit to beat the L1.270 bound
on the best possible decline with the original penalty, as well as
the new tighter one (identical zero denominators). This compares
losses, not action quality. Compare source H action value to raw,
ridge and the matched full loss. Require improved foreign value vs
the full loss too. Require resolved optimization and both sites to
pass the full L1.270 ranking criteria for a candidate. Keep split,
paired controls and all budgets unchanged; no target tuning.
