# L1.32: an independent-product anchor for a known query

Run concurrently with the L1.31 dense witness; no dense results or
new labels enter this probe. Parent is L1.26's Qwen FIT shard set.
The intent is to detect transferable supervision before fitting a
query-only student. This is not an unseen-query test.

[Menon et al., section 4.2](https://proceedings.mlr.press/v162/menon22a/menon22a.pdf)
select a high-scoring negative using the teacher. With only two
documents their loss collapses to a single margin. Instead test that
selection idea on multi-item panels. This is not a replication of
their loss: take the anchor identity only, never the scale of its
logits, and keep preference orientation human. Do not treat centered
uniform margin regression as a new method; [L1.8](../l1-8-signals.zh.md)
already used this idea, also analyzed in
[score-only distillation](https://arxiv.org/abs/2607.11465).

Exclude the entire union of dual product families from construction.
Of remaining families assign three quarters by a fixed seeded draw
to support and one quarter to an ordinary diagnostic. Retain all
14,987 dual cases, including queries with no usable support.
For each strict winner having at least two distinct weaker items,
choose one loser: maximum Qwen (primary), maximum frozen hybrid,
or uniform. Include averaging over all eligible losers per winner
as an additional unequal-count control. Compute the average of
positive minus negative document vectors restricted to the query's
active atoms, giving every winner one vote. This is the gradient of
the mean human margin w.r.t. query scores. Use L1.22's same
FP16 mass and slot caps and same tie order. Hold fixed all queries
where any primary direction is degenerate. Also test random slot
priorities and inversion. Report support, overlaps in selected IDs,
component/cluster/pooled and outside-largest gains, ordinary retention
on the reserved product pairs, and separate supported-only numbers.
Test block 1 then full replay; no retraining on the evaluation outcome.

Require lower bounds above zero on both macro summaries for dual
against frozen and meaningful separation from the equal-cost controls;
ordinary retention >= -0.50pp in both lower bounds and pooled.
No new panel unless a subsequent independent encoder also passes.
