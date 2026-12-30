# L2.52a: shared evidence, frozen TRAIN substrate

[Series](l2-series.md) · [Eligibility](../l2-51-supply.zh.md) · [Exposure](../l1-0-frozen-retrieval.zh.md)

Before computing any rankings. Use only the pinned e5101 NG80 training
roster. Every one of its 853 components with an eligible repeated target
contributes **one pair** of different normalized questions whose sole
normalized positive text agrees. Use the lexicographically earliest
eligible pair of TRAIN ordinals per component. Exact IDs and positive
labels stay per question, no invented positives. These are evidence views,
not necessarily paraphrases. No judgement that another document is
irrelevant. No input question, partner text or label from TRAIN diagnostic,
FiQA, DEV, legacy query embeddings, escrow or sealed sources.

Order by component within each domain. Assign whole components round-robin
to five folds within domain before any score. Also take the first 256 other
components per source by SHA256 of '25201/' and the component ID, minimum
ordinal each; assign round-robin within domain and use only for descriptive
ordinary regression, never training or hyperparameter selection. Preserve
all selected rows. Abort on identity or label mismatch. Report FEVER and
NQ separately, not only pooled; HotpotQA has no eligible pairs and stays
on the ordinary panel. TRAIN cross-fitting does not undo pretraining overlap.

Reassemble all 233,009 original NG67 documents from their pinned sources;
verify the original text hash and prefix against the L1 manifest. Reuse
only matching document shards from enc-v1, restoring all changed rows
from delta-v1. Use D192 after FP16 rounding; check original and restored
examples against fresh single-document forward (cosine >= .99 on identical
budget). Freeze query SlideOn weights. Retain at most 128 native nonzero
keys (value descending then ID ascending), their winning token states and
the original Q64 subset. Require agreement of Q64 with the frozen query
interface, nonempty finite rows and single-vs-batch cosine >= .99.
Stage 32, 256, then full cohort. Compute BM25 over this corpus with the
same definitions as L2.39. No new datasets, no online candidates or
reranking. This stage prepares training data only. Freeze the loss, resource
constraints, controls and promotion gates separately before scoring.
