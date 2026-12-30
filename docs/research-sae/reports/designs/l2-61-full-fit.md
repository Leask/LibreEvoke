# L2.61: clean optimizer test for the fixed centered student

[Failure](../l2-60-shift.zh.md) · [Teacher](../l2-55-feasible.zh.md)

Posting's full fitting loss after **each** AdamW epoch was higher
than that of the zero head. Do not tune the learning rate or activation.
Ask whether the student fits its actual target under a step method
that looks at all data and checks progress, then distinguish optimizer
failure from objective mismatch. Same order, initial parameters, table,
identities, offsets, amplitude and 1,842 training rows as c6001. No
held scoring. No new documents. This compares procedures, not equal
compute or a convergence proof.

Full-batch L-BFGS, strong Wolfe line search, initial step 1, history
10, 32 outer iterations (one iteration per step), fixed endpoint.
Use FP32 network as before, FP64 loss, no gradient clipping or weight
decay. Record actual closure counts, norms and full loss. Check equal
initial predictions and require no accepted loss rise above 1e-7. No
validation or epoch selection. Compare two training signals:
KL to the same atom distribution as L2.60, and MSE directly on the
frozen score projection as L2.54. In each use real codes (Posting),
DF-deranged codes (Identity) and wrong placement (Displaced), using the
L2.56 permutation for KL and the L2.54 competitor permutation for MSE.
Compare within each loss, not between their displaced targets.

Validate with the frozen training target MSE, correct atom KL, including
the within-token term, fraction of true score repair error removed, cost
of errors on previously solved rows and incidence of saturation. For
the KL arm retain the existing L2.60 gate. A lower KL alone diagnoses
optimization, not relevance. For direct scores require >= .05 of
initial MSE removed and at least .03 more than Atom and its own Displaced,
mean slope > .1 and < .10 saturated keys. To claim code geometry even
in fit require .03 advantage in error removed over Identity as well.
Report both arms regardless of performance. No promotion to held scoring
from this trial. If both fit but no geometry advantage, stop treating
a stable lookup ID as evidence of document semantics. Next address
transfer on disjoint training components with meaningful regularization
rather than more embedding or optimizer sweeps.
