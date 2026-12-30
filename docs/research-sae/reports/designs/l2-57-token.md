# L2.57: are different directions required inside each token?

[Fit result](../l2-56-atom.zh.md) · [Solver](l2-55-feasible.md) · [Earlier transfer caution](../l1-12-atom.zh.md)

Use the exact f5501 fitting rows only. For each original nonzero Q64
key extract the position (not vocabulary ID) of its winning query
token. Compare the attainable change from moving every key separately
with the same problem allowing just **one multiplier per token**.
Aggregate starting weights within position, and document responses with
the original within-group impact proportions. This is exactly the old
convex fit problem on the smaller basis. Use the same 256-step solver
and error certificates. Compare to a fixed random permutation of owner
positions among active keys within query (seed [25701, TRAIN ordinal]),
preserving group sizes but not impact masses. No new fits on held rows.

Also decompose KL of the original feasible per-key teacher vs native
into KL of token masses and the remaining conditional KL by the chain
rule. Count how many conflict rows have a token with both >1.01 and
<.99 post-normalization multipliers. That count describes one solution;
only the primal/dual comparison addresses whether the loss *requires*
distinctions. Report all by source as well as pooled.

If the per-key achieved error removal exceeds the token-only upper
bound by >= .20 absolute, prioritize learning distinctions *within*
winner groups. If token-only achieved removal is within .10 of the
per-key upper bound, prioritize training the token policy. Otherwise
report mixed evidence. The actual shared L2.54 student already has
rank, DF and strength; the token restriction is a mechanism probe,
not a bound on that student's capacity. No rank gain inference.
