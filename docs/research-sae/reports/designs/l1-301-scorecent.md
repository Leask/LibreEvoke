# L1.301: score-conditioned supervision, without a second retrieval pass

L1.300 did not establish new weighting gains. Return to L1.251 unit
directions and ask whether the human correction, not predictable
preference, is what a query-only model should learn.

Two prespecified measurements, both on historical TRAIN:
(1) Same-query privileged teacher: use one alternating half to pick
the action, evaluate on the opposite products in four fixed hybrids.
Use a calibration table estimated on the SAME source side of all
OTHER queries in the same market. No label crosses into its own test.
(2) Fit one set of query-only parameters per market and evaluate it
in the other, never using a target label for a prediction. Evaluate
both even if the teacher is weaker: subtracting nuisance can change
how much is expressible in a shared function class. No tail, US FIT
or L1.22 panel. 32 ordinary queries and 16 paired episodes per market
then 2048 and all L1.211 paired probes. Pilot replay, not validation.

At each strict pair orient the centered unit document contrast by
the higher original semantic score. Its label is +1 if the human
agrees, -1 otherwise. Use four fixed equal-width bins of absolute
semantic margin divided by semantic span in that half, crossed with
the sign of each lexical contrast in semantic order (36 cells).
Estimate sign mean in the cell after excluding the entire query,
with one positive and one negative pseudocount. Semantic ties fail
closed. A calibration-only teacher still knows which pairs are strict.
Train four targets: human minus calibrated, human, calibrated, and
shuffled minus calibrated. For shuffled, permute the sign inside
each side/cell and recompute the leave-query-out mean. Use the same
per-half number of comparisons as divisor and the same design and
ridge, so fitted human = calibrated + residual. No target-specific
RMS or hyperparameter selection. Omit halves with no strict pair.
Use L1.289's seven normalized frozen query features; no new document
path, posting or token. Compare raw, reversed residual, and base.
Check scalar replay of the executable query policy on a singleton.

Teacher results are mechanistic only. Student screening requires on
BOTH markets a strictly positive lower percentile (2.5%, 4096 paired
query draws) in ordinary four-cell mean nDCG@10 vs human, calibration,
shuffled and unchanged. Require no mean strict pair loss to these
four, higher mean nDCG than raw and reverse, plus higher mean dual
wins and net than base over the four cells, no private loss, and
higher dual wins than human and shuffled. Report means across settings,
not extra independent episodes. If unsuccessful measure the split
between predictable and incremental components before escalating.
This is a screen only; any breakthrough needs untouched families.
