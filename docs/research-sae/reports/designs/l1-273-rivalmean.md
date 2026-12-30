# L1.273: do judged competitors carry direction beyond exact products?

TRAIN only. No new splits, training, reranking, US FIT or L1.22.
Use L1.245 alternating halves as in L1.272, each direction separately.
Require E and at least one non-E in the source. Group sources by
market, parity and the exact (I,C,S) count triple. Only groups of
two or more can contribute. Do not use held grades or documents
to group, choose, or center a source direction. Freeze both policies
before checking the other side. Use 32 then 2,048 rows per market,
replaying the entire pilot with its own donor pool.

On each Q64 set P to the mean of source E product codes and C to
the mean of the other source items. The primary priority P-C equals
the mean E-vs-rest vector without pair normalization. Compare:
* P minus mean competitor code over every OTHER source in the same
  group, before allocation. This is a matched background control,
  not a negative label or the expected score after a random action.
* P alone.
* A fixed random reassignment of this source's own grades, preserving
  counts (seed 127301, query row and parity), including chance identity.
* Exact mirror, strength, negative strength and unchanged.
* L1.251 full human H on the identical sources as reference. Recompute
  and require exact movement replay. Do not call replacement on a tie.

Use the L1.272 FP16 grid, 2^-32 priorities, constant falls back to
strength, except H uses the original L1.250 scale. Evaluate opposite
halves with strict grades, both fixed L1.264 channels. For a question
with two eligible directions average its scores BEFORE comparing
query means and resampling. Report repair and loss counts as raw
totals. At least 128 questions per site. Require superiority on both
strict and nDCG@10 means and a positive L1.251 paired composite screen
vs all seven controls for both channels and sites. Test superiority
vs H separately, never select a winner on these reused lists. No
generalization CI: actions and shared backgrounds stay fixed. The
test distinguishes same-question direction from mere positive
exposure. Even a pass is a teacher diagnostic, not a student.
