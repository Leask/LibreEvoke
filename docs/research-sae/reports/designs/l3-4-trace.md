# L3.4e: where did the same judged item move?

2026-12-29 UTC, before reading any T2 TRAIN development ranks.
[Prelocked contrasts](l3-4-paired.md) · [Graded ties](l3-0-graded.md) ·
[Earlier opportunity attribution](../l3-0-joint-results.zh.md).

One question not answered by the gross topic gap: did the originally
judged documents change their relative positions, or did the student
mainly move past other corpus competitors? Preserve the 47 arms, labels,
calibration, primary, scale screen and protected supports. No new model,
mining, tie break, panel opening or decision rule. Synthetic evidence
on Ann only. This analysis is descriptive and additional to the slot
decomposition, not to be added to it.

## Exact rank accounting

For a judged item with an eligible score store the numbers strictly
above it and equal to it (excluding self), separately for other judged
items J and all unjudged positions U. Include explicit zeros in J,
never use unjudged items as negative labels. Inactive sparse items have
no rank. Signed dense retains every position. Preserve ordinal, grade
and topic identities; no merging aliases.

Keep the original graded reader and posting accounting. When requested,
extend the score frontier to max(1000, J_total + 100) positions per arm
with exact spill at its last tie. Subtract judged counts taken from the
complete aligned judged-score vector. If an active score falls below the
frontier then at least 100 unjudged positions are strictly ahead. Mark
U >= 100 as censored, not an exact rank or known tie size. Its contribution
vanishes at both cutoffs even if all judged rivals move below it. Always
retain J, including for these censored cases. Do not reuse a hybrid's
rank order for another arm.

Let F(J,U) be the item's expected linearly graded nDCG@10 contribution
and grade >= 2 Recall@100 contribution over its whole tie, with the
original denominators. For two eligible states 0,1 compute all four
combinations of their count pairs. Split the delta symmetrically:

    judged   = ((F10 - F00) + (F11 - F01)) / 2
    unjudged = ((F01 - F00) + (F11 - F10)) / 2

Assign an eligibility change's entire observed contribution change to
coverage; require no such change on any judged position among fixed
support hybrids. Count eligibility changes even at zero contribution.
The mixed ranks need not be jointly feasible; this is a bookkeeping
identity, not a causal effect, relevance claim, or training objective.
A zero net change can hide two large opposing components.

Compare protected both minus blind, both minus frozen, dense minus
both and dense minus frozen. Sum over documents within topic, then
average the three seed differences before resampling the same roots
and draw sequences as the primary. Keep the two metrics, zero topics,
sensitivity exclusion and identities. Require each observed endpoint
and the paired mean to agree with the original metrics within 1e-11.
Report individual paired component intervals, never sum their limits.
No component may substitute for the main contrast.

## Rejection fixtures

Check all four corners against explicit tiny tie permutations. Include
missing support, signed negatives and zeros, weak and zero grades, empty
denominators, changing boundaries, an oversized tie, > 1,000 judgments,
crossing the recall cutoff, eligibility substitutions at equal totals,
cancellation, different root sizes and shifted identities. Run both
retrieval readers with and without tracing on synthetic blocks including
a full 47-arm comparison. Require original fields exactly unchanged.
Use a single numerical thread. No live scoring, new deployment,
evaluation reruns or access to the remote data for this check.

## Additional full-position check before running it

Use two synthetic query rows, the L3.4a repeated-tile generator at
2,303,643 positions and 42 toy diagonals, and a 4-dimensional synthetic
signed teacher with 2,301,297 slots. Independently scan every output
column by position for the strictly higher and tied counts on a short
judgment list. Compare all traces and original fields, then test the
47-arm panel checker and shared draw order. No frontiers are shared
between retrieval arms. Bound the run to 3 GiB peak RSS, 120 seconds,
one process and one numerical thread. Not a latency or quality estimate.
