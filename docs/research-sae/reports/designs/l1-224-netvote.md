# L1.224: a shared direction from actual finite net votes

L1.223 cleared the pilot concentration floor for net only. Use
frozen source TRAIN margins and all 13 axes. No additional samples,
target input at fitting, choice of axis using test results, or changes
to support, bank, FP16 or movement. Use each source separately. Pilot
the first 32 training and evaluation episodes on the full source bank
then replay the pilot before fitting all. Pilot is only a wiring check.

Fit one direction by maximizing the signed dot product with all
tie-stable net votes subject to unit norm. For each source episode
divide its votes by its own number of stable comparisons; otherwise
give zero contribution. Normalize the resulting three-dimensional
sum once. Use no destination outcomes to build any encoder.

Compare against: unnormalized episode pooling; the same exposure
mask with the sign of the actual grid margin-sum difference; all
grid margin-sum signs; all continuous margin slopes; balanced
episode sign reversal (seed 121601); reflected action; no movement.
Log zero priority vectors; a zero main cannot pass. Full fits must
also beat all L1.217 scores on the identical destination with matching
nonzero movement. Check exposure and prior zero before interpreting.
Diagnostics: source concentration, coefficient and direction agreement,
individual changes, private comparisons, gross repairs and losses.

Require strictly more dual wins W and net wins P than each reference
and nondecreasing private correct count vs identity in both directions.
No secondary arm promotion. Failure should distinguish directional
noise/cancellation from missing discriminatory examples. No new
validation or replication access.
