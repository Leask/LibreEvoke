# L1.241: direct training on legal two-endpoint actions

L1.240 left at most 6 ES and 10 JP new wins under private protection.
On each TRAIN source use all its legal relocations, starting at raw.
Only use Q64 ID for deterministic ties, never as a learned feature.
No bank, slate, judgments, partner or reference stats at target encoding.
The unmodified raw step is the zero-utility fallback. No new retrieval.

For one source query, freeze the other query's raw action. For each
edge compute exact shared and private changes of strict margins. Target
one third of the change in W + P + average private correctness. W and P
refer to the shared pair; preserve strict loss treatment of ties.
Main fit: replace each changed sign by its probability under a uniform
additive perturbation on [-r,r], where r is that judgment's largest
absolute margin effect among all legal edges. Use the same r at the
raw origin. r=0 contributes nothing. Thus unchanged wins near an
attainable boundary matter without counting them as measured gains.
The partner's raw signs remain fixed. This local objective need not
equal simultaneous realized gains. Compare with literal outcomes.

Solve a unit-ridge least squares system over per-query means; every
query receives one unit of weight including those with all zero targets.
Use only relative endpoint strengths, capacities, movement direction,
magnitude, utilization and interactions. No target calibration. Pick
largest strictly positive prediction rounded at 2^-32; abstain if none.
Additional controls: train smooth using raw winners instead of grades
(orient the shared pair by the joint raw margins together); and donor
only, replacing the response by its donor-conditional mean and averaging
predicted scores over legal destinations per donor at inference.
Break equal scores by source then destination atom ID. Also compare
to the exact uniform expectation over legal destinations given the
main action's donor, preserving abstention and donor sign. Include raw,
unchanged, and L1.240 heaviest. No selection among control policies.

Pilot both source fits with 32 destination episodes, then check exact
prefixes and replay single queries. Report fit-side exposure and
actual simultaneous W, P, gross changes and private counts. Advance
only if the smooth model strictly beats every control and the matched
expectation on W and P and retains private vs raw and unchanged in
both markets. This is a TRAIN gate, not independent replication.
If it fails, inspect whether there is any actual training-side lift
before expanding supervision or model capacity. Preserve all panels.
