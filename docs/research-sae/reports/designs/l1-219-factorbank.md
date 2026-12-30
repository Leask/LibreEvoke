# L1.219: crossed source bank and coefficient vector

This development-only diagnosis cannot qualify a model. Do not pick
the better diagonal or use US FIT for tuning. Keep independent query
encoding and the original US FIT rows. Lock both L1.217 fits, change
only the reference bank used at encoding, and replay the diagonal
against L1.218 (score and motion). Bank includes both size and mix;
with two banks we cannot identify language or population effects.

Order the cells by coefficient source then bank: EE, EJ, JE, JJ.
Use the exact original lookup, midranks, tie order and FP16 transfer.
Pilot on fold 1, then replay within all five. Verify all budgets,
posting visits and live scores. Report W, P, ordinary, same-winner
with count, group and linked-group views as before. No new labels.

For each edge of the square, measure (i) mean L1 movement distance
divided by the sum of both L1 budgets per query (zero if both zero);
(ii) gross W flips, gross changes of P and distinct links where W
changed. Decompose the diagonal difference into equally weighted
edge effects per factor; also report the cross difference. Count
change is not sensitivity when repairs cancel losses.

Call one factor more disruptive only if the sum over both parallel
edges exceeds the other sum for query distance, W flips and changed
links (counted separately per edge) on both full FIT and without
fold 0. Otherwise treat the effect as mixed. No magnitude threshold
or parameter selection based on the outcome. If bank sensitivity
dominates, next test whether the input statistics are reproducible
within a market before spending any new labels on fitting. If weight
sensitivity dominates, test coefficient stability first. If mixed,
study both as sources of uncertainty, not two independent gains.
