# L1.153: one low-rank step before real query selection

Historical FIT only. Verify the paired L1.152 zero, frozen fold documents
and lexical scores. No teacher, new split or intervention on documents.
Do not learn from the pooled predictions. Use all captured effective
query tokens before the SAE head, with L1.151's batch boundaries.

## Training

On each four-block complement form the six L1.147 objectives at the
paired zero with ordinary training RMS. Average their negative unit
score gradients as in L1.150. Contract with the corresponding frozen
document postings, then differentiate the live head at old Q64
identities. This is a local benefit for the current support, not a
derivative through discrete identity changes. Check held gradients
are zero. For token inputs X and their benefit gradients Z choose
leading singular vectors u,v of X^T Z using training rows only.
This maximizes the first-order benefit for unit rank-one updates.
Apply to all tokens of a query independently:

    x' = FP16(x + .01 clip(x u / rms_train(X u), -3, 3) v).

A single bounded step, no line search. Normalization and clipping
control the applied scale; the unconstrained optimum is not a
guarantee about this finite step. Negate the update as one control.
In another, permute inputs of the residual branch within query
before learning and before evaluation (fixed seed 115301), leaving
the actual head inputs and activation gradients in place.

## Endpoints and decision

Use actual BF16 head, token top-32, max pooling, nonnegative gate,
FP16, then stable Q64. Compare the same learned update under frozen
pre-update token top-32 and original Q64 IDs (updated strengths,
including zeros). This is a counterfactual, not an extra model.
Also isolate terminal Q64 replacement by gathering original IDs
from the updated token selection. Charge all 64 fixed slots even
if some become zero. Measure actual selected posting traffic as
sum of document frequencies across FIT for each held query once.
Check fold 1 and replay it before interpreting the pooled report.

Require strictly higher W and P under count, component and linked
weighting than paired zero, historical soft, hard, lexical, L1.147,
L1.149, fixed, sign and permuted controls. Preserve ordinary and
agreement wins at all three weightings against paired zero, soft and
lexical. No increase in total posting traffic against paired zero.
Apply separately to pooled and outside the largest block. Diagnose
where flips originate with the intermediate endpoint, not by picking
a different candidate. If the direction lowers train objectives but
loses at actual cutover, test selection-specific supervision instead
of increasing rank or optimizing the step size. Keep confirmation,
replication and reserve sealed.
