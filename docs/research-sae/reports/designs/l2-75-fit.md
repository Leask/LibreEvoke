# L2.75 fit: clarify the human-only endpoint before any training

[Locked study](l2-75-projection.md). Each interpolated guard must use
the Human matrix trained in its **own** token and atom basis. Token
and Wrong use the main Human fit. Mean and Scramble need matching
human-only anchors internally, otherwise the feasible endpoint property
does not follow. These are not extra selectable arms. Use the same
solver and objective. Record all seven trajectories per fold. The
comparison and gate remain unchanged. Normalize stored FP32 token and
atom vectors again in FP64 before matrix products; keep the all-token
mean as stored, cap any roundoff above norm one.

Use the already pinned opponent arrays, with training sets only for
training. Record human logistic loss on held judgments in each fold
(after all fits), using the historical 32-opponent score scale for
that diagnostic only. Check the gradients on synthetic toy problems
with finite differences, the operator-norm bounds by SVD and student
logits against direct full-sparse scoring. Memory reports cover live
tensor allocations, not the size of a running inference system.
