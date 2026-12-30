# L1.104: does a candidate's peak token identify useful support?

Historical US FIT only. Freeze L1.101 folds, labels, train-only DF,
ridge fit, no-op rule, strongest 48 anchors, FP16 Q64/D384 and action
budget. No use of L1.100 privileged actions. Block 1 smoke before full.
Score actual simultaneous choices on held rows. No online product input.

Append 14 columns (linear, not quadratic) to the 77 static covariates.
Each of the two slots contributes L1.103's peak fraction, mass fraction
within two positions of that peak, log firing depth, relative position,
tie flag and share of anchor mass with that first peak position. Add
peak state cosine and a shared position flag for the pair.

Controls: independently permute token assignments inside each query's
weak and reserve groups (seed 110104 + query offset; preserve anchors and
the 77 static columns). Also train 91 coefficients with dictionary-only
evidence instead: mean, SD, minimum, maximum, second maximum and nearest
anchor mass share per slot over 48 cosines, cosine between profiles,
shared nearest anchor. Compare saved L1.101 predictions, within-query
label permutation, nearest other legal DF at fixed removal and just
removal. The latter two use the learned outgoing slot and firing rule;
the fitted heads share the same cap, not necessarily realized cost.
Log realized movement, differing choices and held DF separately.

Require both strict dual W and net P up pooled and component-weighted
vs every control including L1.50, pooled W and P up outside block 0
vs L1.50, no pooled or component harm to ordinary or same-winner vs
L1.50, and nonincreasing total held DF for the learned policy. Failure
ends this readout; no threshold or capacity search on these outcomes.
No fresh validation, deployment or claim of replication.
