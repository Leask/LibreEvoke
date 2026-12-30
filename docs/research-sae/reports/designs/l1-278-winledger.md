# L1.278: where does the realized opposing loss improve?

No parameter fitting. Replay the locked L1.277 ray, permuted
ray and ordinary-only policies on each source and destination
L1.211 TRAIN panel. Use each model's original source temperature.
Require exact actions on destination and matching W/P on both
sides, plus the published joint training loss drop. First 32
episodes, reproduce their prefix, then full panels. No new
splits, US FIT, L1.22, reranking, releases or deployment.

For each question, take the centered movement constraint from
L1.216. The two extreme signed margin changes are plus and
minus the linear support function R. Fill positive capacity
from the largest document difference and negative from the
smallest. These are separate per-question optima for diagnosis,
not a learned common policy. Boundary zero is not a strict win
or loss. With each pair of native margins m, both-correct W
is possible iff both m+R are strictly positive and guaranteed
iff both m-R are strictly positive. Dual loss is the negative
counterpart. Net P = W - dual loss. A group is locked if both
indicators have identical possible and guaranteed values.

Partition rows by locked, unlocked but W and P stationary,
W repair, W damage, escape dual loss without W change,
enter dual loss without W change. Assign W changes first.
Use the actual signed B data loss drop per episode (positive
is favorable) and average with the corresponding drop after
reversing BOTH labels to get its even part. Odd = actual -
even. This is a fixed-model decomposition, not retraining.

Measure net signed sums, not percentages of absolute movement.
Report subgroup sums divided by all episodes and counts. A
majority claim needs positive total drops and contribution
above half in BOTH training sources. Assess separately:
locked alone, all stationary together, and sign-even alone.
These tests overlap; do not add them. If locked dominates,
test an attainable-mask control; if only stationary dominates,
investigate action-dependent crossings; if the even part
dominates, separate label-symmetric and odd terms. Otherwise
do not choose a new loss from a single market. No model
qualification from this experiment.
