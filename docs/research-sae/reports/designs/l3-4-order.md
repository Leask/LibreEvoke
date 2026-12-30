# L3.4o: can the protected head order two useful documents?

2026-12-29 UTC, before opening T2 TRAIN depth or general. Descriptive
addition to the [paired lock](l3-4-paired.md) and [rank trace](l3-4-trace.md).
No new model, query, scoring pass, tuning rule or acceptance endpoint.

## Identification problem

[L3.1](../l3-1-first.zh.md) improved many FIT margins with few crossings.
The original graded top-ten metric can improve when a 3 overtakes a 0
without reversing any 3 vs 2. Conversely it can miss all 3 vs 2 changes
below the cutoff. Even the judged component pools several types of rival.
Hypothesis: training on the real direction can change these fine orders on
new topics more often in the correct direction than a matched blind head
and a random-label head. Crossing mass without a positive net is not success.

[T2Ranking](https://arxiv.org/abs/2304.03679) supplies graded judgments.
[Carterette and Bennett](https://maroo.cs.umass.edu/getpdf.php?id=825)
motivate counting correctly ordered preferences separately from relevance
at a cutoff. This is our paired decomposition of implied preferences, not
their metric, direct pair annotations or an unbiased estimate on all pairs.

## Fixed calculation

Only in the same approved reducer as the 47-arm TRAIN comparison, after
authentication and primary calculation. No FIT, third-pair lookup, raw
texts, general-panel analysis here, reserved or independent data. Across
the 1,249 depth topics, use every ordered pair of distinct judged positions
with grades (3,2) once, including different IDs with the same encoding.
No unjudged comparisons. Preserve zero-change topics. Eligibility is the
frozen hybrid's; require it unchanged on all studied protected heads.
Compare WeMM on exactly that support, not as a substitute for full recall.

J is the count of other judged items strictly above the item. For eligible
positions, higher score iff smaller J; equal J is a tie. Verify contiguous
blocks and sizes including judged grades 0/1 and ranks with censored unjudged
counts. Pair credit is 1, 1/2 or 0 for a win, tie or loss. For transition A
to B let d be the difference of their credits. Per topic report:

    net = sum(d) / M
    moved = sum(abs(d)) / M
    gains = (moved + net) / 2
    harms = (moved - net) / 2

M counts all labeled 3 x 2 pairs, not just scoreable or moving pairs.
Missing support contributes no change, not a tie or a loss. Report pair
availability both as an overall count and mean topic fraction; never infer
knowledge of an unavailable order. Changes in opposite directions must
not cancel in moved. Include both-blind, noise-blind, both-noise and
dense-both (protected heads). Both-noise net must equal the difference
of the first two; calculate its interval directly. Average over the three
paired seeds after computing per-pair movement; use the existing 4,096
depth root draws and verify the witness. No resampling of pairs as IID.

Positive net vs blind and noise would indicate useful order transfer even
if nDCG is flat. Movement with no net advantage motivates a check of
direction supervision and interference. Little movement cannot identify
insufficient representation vs binding constraints; use the
[margin analysis](../l3-11-spectrum.zh.md) before changing capacity.
Report estimates and descriptive intervals, not multiple new tests for
advancement. Do not infer causality from this analysis.

## Before live use

Synthetic only, one CPU thread, <= 120 seconds and 3 GiB per rehearsal.
Require agreement with direct score comparisons including ties and partial
coverage, recovery of movement below both cutoffs, rejection of inconsistent
tie counts, changed support and shifted roles. Exhibit both directions of
metric disagreement, cancellation across seed or pair, and equality of the
ordinary 47-arm primary with and without the supplement. Do not edit frozen
scorers, re-grade raw material or borrow another panel if evidence is weak.
