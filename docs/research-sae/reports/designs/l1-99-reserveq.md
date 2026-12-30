# L1.99: what can the missing query atoms change?

L1.98 closes label-count scaling for the tied gate. L1.63 allowed deletions,
not new latent IDs. Before training a different encoder, measure whether
latent IDs just outside the query support can uniquely change enough outcomes
to justify a support-changing experiment. Historical US FIT only. No fitting.

Keep the original Q64 as the source of truth. Run the pinned SlideOn query
encoder with a 128-atom cap and the same token k. Sort positive returned FP16
scores by descending value, then ID. Require at least 99% aggregate overlap
on the first 64. For ranks 65-128 retain only absent IDs no stronger than
the weakest original atom. Do not backfill from an inconsistent top 64.
Record coverage and the unmodified scores. No re-encoding of documents.

Use exact L1.50 lexical weights and D384 semantic data. For each original
comparison independently allow 0 to 4 deletions among its query's weakest
16 slots, or the same number of swaps with the reserve. No reweighting.
Compare at most 1 and at most 4 changes. For each budget take the best
prefix sum of sorted removal benefits and sorted incoming contributions.
Limit a swap to available IDs. This enumerates exact best margins per side
(up to arithmetic precision); require improvement beyond 1e-10 to count
a newly rescued side. Report numerical near-ties. Check by enumeration
on tiny data. Count wins only if both sides of a reversal win.

Measure incremental reach over deletion-only and count both possible gains
and lost opportunities. Count the comparison group coverage and ordinary
preference exposure. The answers here allow conflicting actions on the same
query, use gold outcomes, and ignore DF cost: not a candidate or an estimate
of attainable gain. First target fold 1 then all five. Consider a shared-action
follow-up only if 4 swaps uniquely rescue at least 150 reversal pairs and at
least 20 of them are outside block 0. Otherwise stop this swap family.
Do not use the evaluation outcomes to construct a deployable selector.
