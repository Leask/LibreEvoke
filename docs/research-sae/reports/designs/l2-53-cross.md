# L2.53: isolate the ordinary regression, no training

[Source](l2-52c-partner.md) · [Readout protocol](l2-52d-audit.md)

Before computing counterfactuals. L2.52 showed an ordinary-panel nDCG
loss of .03196 for Paired vs Hybrid. All three learned arms regressed.
Do not try another donor weight. Distinguish the contribution of support
from that of relative amplitude for the predesignated Paired learner.

Use every held prediction, original calibration, Q128 input and full D192
background. Restore the learned impact vector *before* hard support
selection. Cross two interventions: use original / final accepted keys,
and frozen / learned pre-mask amplitudes. A=(old,old), B=(old,learned),
C=(accepted,old), D=(accepted,learned). Always restore original semantic
mass, keep lexical lists untouched, and verify A and D against v5201.
B and C are replay counterfactuals, not refitted models. Keep rejected
swaps on their original support; equality of A,C and B,D on those rows
is required. Verify unchanged work within each support.

Attribute support by ((C−A)+(D−B))/2 and magnitude by ((B−A)+(D−C))/2.
Report the interaction D−C−B+A. Require exact reconstruction per query.
Use L2.52 source-stratified resampling, report ordinary macro as primary,
paired macro separately and by-domain point contributions. Call one
mechanism dominant only when its nDCG effect is negative, exceeds half
the total loss in magnitude and the 95% upper bound of its contribution
minus the other is below zero. Otherwise unresolved. Neither outcome
authorizes moving a threshold, deploying a replay or tuning the old
split. Use the result to localize the next **training** intervention.
