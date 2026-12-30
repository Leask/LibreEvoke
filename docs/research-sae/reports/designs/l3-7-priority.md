# L3.7: can we repair the student's ordering without buying a larger move?

TRAIN mechanism check only. [L3.2](../l3-2-policy.zh.md) is already visible.
These questions are neither new evidence of generalization nor selection data
for [the primary corpus comparison](l3-4-paired.md). Do not touch that lock.
The retrospective part below is descriptive. Lock the new local intervention
before seeing any per-question opportunities.

## Why not another magnitude or reachability loss?

[L1.250](../l1-250-influence.zh.md) already used maximal attainable margins
and triangular weights. Same-side gains underperformed equal voting after a
product change. [L2.36](l2-36a-crossings.md) already studied signed crossing
gradients. [L1.290](../l1-290-pairmoment.zh.md) found no incremental benefit
from second moments. [L1.101](l1-101-oneswap.md) tried a reserve substitution,
not a priority exchange on unchanged support. Do not retry these as new ideas.

[Burges, sec. 4.1](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf#page=8)
uses the metric change from swapping two ranked results. Here the swap is of
two *query priorities*, not results. Recompute all mass cutoffs and all eight
human comparisons jointly. The metric can change on documents other than
the one motivating a repair. This is neither LambdaRank's gradient nor a
claim that a privileged teacher can be compressed.

## A. Extract what is identified

Use only [tp3202](../l3-2-policy.json), SHA-256
573c976ab980f662ef40a9cdc120d9a423f361fb8cf91527a431d875136fc870.
Keep the exact four constant actions in l3_train_policy.py. On one learned
ordering each signed gap is affine in step. So both positive and negative
parts of its half-credit change from zero are individually nondecreasing.
Difference the published gain and harm **separately**, in fine/coarse
groups, scaling by three partition seeds. A tie at a shell endpoint splits
credit. Also subtract the same-seed controller contrasts to recover the
per-seed net changes. The controller cancels. Require both ledgers agree.

Bound the mean net under a hypothetical uniform step on [0,B] by integrating
the lower and upper rectangles for each monotone component: left gains minus
right harms, right gains minus left harms. Do not interpolate a crossing time
or infer overlap, unique questions, causal effects, or confidence from
aggregates. No tuning or choice of a new production budget.

## B. Local counterfactual, no new fit

Only after separate resource admission and receipt verification on Rio.
Reuse the exposed first 256 singleton TRAIN questions of ta3103/tb3101 via
the pinned L3.2 reader. Reproduce all three outer partitions (31011, 31013,
31019), their four scales, their fixed 1/8 changes and frozen group means
before accepting an audit. Train the original direction on the other 192
questions, never on the inspected root. First 8 held examples of seed 31011
before the full 3 x 256. Check replay. No new labels, no third pair.

At 1/8 (published middle nonzero step, not an independently chosen optimum),
stable-sort the 64 original atom priorities low to high. Interchange each
unordered pair of positions once, including inert swaps. Recompute the
bottom-half donor and top-quarter receiver with fractional boundary atoms,
not just the endpoints: unequal masses change intermediate assignments.
Keep all atoms, positivity, total mass and TV from frozen exactly fixed
(up to floating arithmetic). Distance **from the student's action** varies.
Evaluate the original action separately. Relative to it, a safe rescue
improves at least one pair with no loss on ANY pair, including coarse. Count
how many questions have a rescue of a student-induced loss versus only an
old miss. Include the baseline as a fallback for the best net change.
Report all ties at half-credit. Use the same direction routine; recompute
raw margins, no sum of independent upper bounds. Flag near-zero nonzero
margins (<1e-10) and withhold the mechanism gate if such a boundary could
change an opportunity. Compare on small fixtures against independent
fractional interval intersections. A uniform random transposition, including
inert choices, is a descriptive reference, not a deployable alternative.

Pre-commit a supply gate, not a significance claim. Count topics with safe
repairs, not the number of swaps. At least 16 distinct topics in EACH
partition, of which at least 8 occur in all three, plus a positive excess
of the pooled best safe lift over the uniform swap, is enough to investigate
whether priority supervision transfers. This low floor only rejects a very
thin target; it cannot qualify any model. Otherwise abandon direct local
swap labels on this panel; distinguish insufficient opportunities from a
failed student. Keep joint document/query representation and real-corpus
evaluation as priorities.

If viable: prelock a separate, strictly nested experiment. Generate labels
on inner-held training questions ONLY, rebuild inside each outer training
fold, and test one query-only score matrix against the old direction, an
equal-mass ordinary-gradient control on the same selected questions and
a mismatch control. Do not train on the outer diagnostic's oracle choices.
No online swaps, reranking, new posting, or new corpus arm.
