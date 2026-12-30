# L1.160: is there shared slot utility before projecting through the head?

Historical FIT training complements only. Replay the archived L1.158
candidate bands and the L1.155 finite training labels, checking the
counts. No training or policy choices on held queries.

For each query and side independently, average the signed 8x8 utility
over the other side. Center the eight resulting values then normalize
their L2 norm; assign zero to a flat vector. Positive outgoing means
desirable to remove, positive incoming desirable to add. Repeat with
the pre-head force on the same 16 identities (negate outgoing, then
center and normalize), before any dictionary Jacobian.

Predict each signed slot from other linked groups in the same training
complement, using the same atom ID and side. Compare a mean over all
matching occurrences with a nearest-context mean. Context is binary
intersection count among the original top 56 atoms, excluding atoms
present in more than 5% of the complement. Average ties. Fall back to
the same-identity mean with zero overlap and use zero if no witness.
Neither method observes the target utility as an input. Upstream
fits and label scaling remain shared, so this is not a validation set.

Compute the dot product per query (no renormalization of the
prediction) and average over queries and separately over linked
groups. Compare with 63 permutations seeded by 116001 plus fold.
Permute whole 16-position target vectors between queries in the
same joint quintile bins of 64th strength and relative band span;
both target and source change together. This retains slot rank,
role, within-query dependence and coarse amplitude context, not
exact amplitudes or linked-group dependence. Report empirical
95th percentile as a diagnostic, not a significance test.

Before pursuing an identity-specific model require positive alignment
above the control percentile at both weightings in every complement,
for the same side and target. For context require that also for
the matched context-minus-identity difference. Inspect coverage and
nonzero evidence separately. A negative diagnostic does not rule out
other target representations. Use the fold 1 smoke and exact replay,
keep independent panels sealed.
