# Offline teacher protocol: L2.42a and L2.63

This is a navigation note added after L2.63, not a new preregistration.
The original L2.42a model, scoring and batching specification is in
[the frontier design](l2-42a-frontier.md). See the
[FiQA result](../l2-42a-teacher.zh.md) and
[scoring implementation](../../../../scripts/l2_frontier_teacher.py).

[L2.63](l2-63-veto.md) reuses the verified checkpoint and the functions
for tokenization, length-bounded batching and last-token logit differences.
It does **not** reuse the finance instruction, the candidate pool, the
decision criterion or the FiQA scores. The evidence instruction and
controls are specified in its own design. See the
[omission result](../l2-63-veto.zh.md) and
[veto implementation](../../../../scripts/l2_veto.py).

The L2.63 design referred to this filename rather than the combined
frontier design. This pointer keeps the exact pre-inference design bytes
verifiable against both Rio receipts.
