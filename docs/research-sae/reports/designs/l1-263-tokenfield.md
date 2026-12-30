# L1.263: does alignment of deletion responses matter?

Offline information test, not a student. Use only the L1.245 TRAIN
lists, the unchanged L1.251 two directions per half and L1.261 token
interventions. No reversal, US FIT, L1.22, new splits or online
reranker. Run 32 per site, require prefix replay, then 2,048 each.

For each query form the n x 64 matrix of L1.262 relative pre-cut
responses, centered over deletions per atom (A). Use human votes H
from one half of the products. The dot product A H assigns a signed
credit to each deleted token from those votes. Map this back with
A^T / n. Thus the primary priorities are K H, K = A^T A / n.
This uses the original mass allocator, not a new scoring feature.
A missing matrix or zero priority falls back to native strength.
No intercept, free scale, tuning or new trained parameters.

A control independently rotates each column over deletion positions
(seed 126301 and query index). It preserves every marginal response
and all three L1.262 statistics. Its covariance has the same diagonal
D and expectation D by independent shifts of centered columns.
Use the same shifts for both halves. Evaluate K H, rotated K applied
to H, D H, off-diagonal (K-D) H and its rotated counterpart, K B
(B uses the base engine's signs on far comparisons), unchanged H,
raw strength and no movement. Replay the original H actions exactly.
A comparison of off-diagonal actions is descriptive, not a fallback
winner. Do not assume additivity after allocation or ranking.

Evaluate both directions on the other half, retain queries with
undefined metrics as zero differences. Compare K H to rotated, D H,
K B, raw and no movement: both mean strict accuracy and nDCG@10
must improve, and all paired fifth percentiles of their equal average
must exceed zero, by L1.251 screening in both markets. Report H as
a privileged reference, not a gate. If not passed, do not train an
encoder on full token covariance alone. None of this licenses a
confirmation run.
