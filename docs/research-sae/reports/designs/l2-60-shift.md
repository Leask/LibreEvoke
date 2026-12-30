# L2.60: remove the common mode before the bounded impact transform

[Diagnosis](../l2-59-scale.zh.md) · [Original lock](l2-58-posting.md)

The L2.58 Posting head has within-question raw differences but saturated
positive outputs. Test a single structural change. With active original
weights w, subtract sum(w*g)/sum(w) from the raw head logits g within
each query *before* tanh. Mask padding. This is not equivalent to
centering after tanh (the latter cancels on mass normalization).
It preserves all pre-squash pair differences. Adding a query constant
can no longer switch the whole head off, but the network can still
emit constant logits. Near the origin the normalized forward derivative
is unchanged, because subtracting a common log multiplier has no
effect after normalization. No claim that the centered map spans
every point of the old ratio polytope.

Use t5601 fitting rows only, stored i5801 descriptors and derangement,
the same Posting, Identity, Displaced triple, teacher distribution,
initialization, minibatches, optimizer, schedule, mass and DF. Restore
all weights; report raw and effective statistics including mean slope
and fraction of active keys saturated. Gate on original L2.58 fit and
geometry criteria, plus Posting mean slope > .1 and below 10% saturated
keys. Compare each estimate to the same non-centered arm. If the
saturation disappears without MSE benefit, distinguish the output fix
from a substantive solution; do not vary centering or activation.
Do not inspect held outcomes. No new data or reranking.
