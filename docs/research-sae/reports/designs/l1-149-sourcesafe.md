# L1.149: can training source agreement transfer?

L1.148 rules out simply scaling the new score displacement to fix
linked agreement risk. Test one difference from L1.147: expose the
four fixed training blocks separately instead of pooling them. These
blocks are not independent replicas. Upstream models still use all
four, never the target. No new split, weights, gain, teacher or data.

## Method and matched controls

Keep the original 768-vector residual, full complement ordinary RMS,
32 full-batch steps of length 0.5/32 and all L1.147 encoding, fixed
support and evaluation rules. Normalize each of six loss gradients
separately *within* each training block before taking a common step:
minimum-norm convex combination of 24 unit vectors. Solve the simplex
QP, verify feasibility and the first-order supporting plane (1e-6
tolerance); abstain at norm below 1e-7. Check actual minimum alignment.
This is not a guarantee for finite steps, ties or an unseen block.

Train the normalized mean of those 24 vectors and the same constrained
solver with L1.147's within-document permutation. Negate the final
shared head as a sign control. Compare to archived L1.147 endpoints
with identical data, number of passes and parameter path budget, not
equal runtime or equal actual motion. At the initial point also record
the worst source cosine for L1.147's pooled update using the exact
source row and link masses. At the end replay all 24 training losses
for its saved v to test whether pooled improvements hid regressions.
No held labels enter the choice or extent of the update.

## Decision

Pilot block 1 and replay it. Verify frozen soft scores against L1.147.
Require strictly better W and net wins on reversals under count,
component and linked aggregation versus every archived arm (including
hard cells), matched mean, permutation and sign controls, overall and
excluding block 0. Preserve ordinary and agreement wins versus lexical
and soft in all three weightings in both scopes. Report agreement
linked risk and held rank flips separately. If training alignments
are fixed but agreement still fails outside, stop adding source
constraints to this head. Do not open L1.22 confirmation or replication
or make production changes.
