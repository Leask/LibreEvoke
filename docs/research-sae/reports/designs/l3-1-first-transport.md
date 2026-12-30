# L3.1d: simultaneous repairs at the movement actually spent

Locked after [the 42 fits](../l3-1-first.zh.md) and [pair audit](l3-1-first-audit.md).
Only the same 256 T2 TRAIN rows and five disclosed documents. No gradient,
unseen topic, held family, candidate mining or calibration change.
[L2.82](../l2-82-box.zh.md) found unused per-pair slack;
[L3.0](../l3-0-joint-results.zh.md) found a serious cost to maximizing
selected margins. Ask about **minimal transport** instead.

Normalize each query to probability mass p; preserve at least 0.0001 p
on each original key, no new keys. Use the original mass, temperature
and lexical offsets for scores. The four grade 3 vs 2 and four useful
vs zero differences are affine functions of new mass. Keep each original
strict win at margin at least min(its original margin, 0.0001); retain
nonnegative ties. Do not force improvements in previously wrong coarse
pairs. Enumerate all nonempty subsets of the initially lost fine pairs
(up to 15 per question); require selected margins >= 0.0001. Ignore
changes among other **already lost** pairs. For each feasible subset
solve for the smallest TV, half the L1 distance from p. Require matching
primal and dual values and witness the sign conditions. For infeasibility
require a separate minimum common-slack certificate. Abort on ambiguity.
Include keeping still at cost zero. Report success at the **largest
simultaneous subset** for each budget, not a union of separate wins.

Primary budget per query is the arithmetic mean TV that the protected
both fits actually used for that question across the three seeds. No
pooling unused mass between topics. Also report unrestricted TV as
a limiting reference, repair-all costs and the number of repairable
questions. Compare actual wins without conflating the average-budget
oracle with a per-seed upper bound. TV controls moved mass, not L2,
amplitude, joint realizability by one encoder, or third-party rankings.

If more than half of the 367 errors are jointly open at this budget,
prioritize learning allocation rather than spending more. If fewer,
but a majority is jointly open without the budget, identify the
difference between a few large moves and many small ones before
deciding on an adaptive head. If neither, test representation changes.
No model promotion or test access follows any outcome.

Synthetic counterexamples first. One idle CPU on Rio at nice 15 under
the L2 lock, no GPU, <=240 seconds, <=4 GiB, require 16 GiB RAM and
disk available. Only verified source hashes and aggregate results leave
the node. No changes to existing receipts.
