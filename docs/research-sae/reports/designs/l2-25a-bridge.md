# L2.25a: identify the missing between-pool margin

[Series](l2-series.md) · [L2.4a](l2-4a-bank.md) · [L2.21](../l2-21a-groups.zh.md) · [L2.23](../l2-23a-intent.zh.md) · [L2.24](../l2-24a-spend.zh.md)

Before mining. No more budget tuning. Return to the uncompressed mSlideOn Q64/D348 and frozen lexical calibration. L2.4a projected **all** off-list scores onto the subspace orthogonal to their mean. Raising all 16 outsiders by any amount left that objective unchanged, even when all 16 overtook a known positive. This is not a new citation for Margin-MSE; it is a missing degree of freedom in our sampling design.

## Labels and held boundary

Use L2.21 A+B as both training queries and the **entire** allowed mining corpus. 398 lists, 7,055 titles; no remaining FIT titles in the bank. For each query use its highest occupied grade (record cases without E). No negatives from unjudged items. Exclude the whole original list; use L2.4a's interleaved four unique titles each by lexical, sparse and dense scores and four random titles (seed 22501), with original ordering and tie-breaking. Same frozen w01 WeMM+BM25 and b01 mSlideOn+BM25 scales. Ignore DEV, seals and ES. The existing b01/w01 calibration was fitted on exposed FIT; the experiment is not confirmation.

For extra score vector z and the **mean** z* of the best known grade, L = mean(z) − z*. This axis is observable from teacher and student without requiring a binary label for a new product. For a teacher t, the mean squared difference of anchored margins is exactly

    mean(((z − z*) − (t − t*))²) = mean(center(z − t)²) + (L(z) − L(t))²

where the square on the left is **inside** the mean. Keep all human strict pairs on the original list with mean logistic loss. Add half the centered error and, except for Center, half the missing squared error. Compute frozen bridge residual r = L(t) − L(z0) on the precise training layout. Use the same original teacher-centered term in every arm:

- Center: no bridge penalty, the missing-axis control.
- Global: train toward L(z0) + mean(r) for every query.
- Shuffle: train toward L(z0) + r of another query, one random cycle, seed 22502.
- Link: train toward L(t), the only candidate.

## Fit gate before cross-pool work

Require at least 256 queries with a labeled E, at least 256 nontrivial residuals (absolute >1e-4), SD >1e-3 and finite nondegenerate shuffled residuals. Stop on drift. Check first 32 rows against the canonical FIT reference for bank scores at the same stored precision; exact replay of all 398 training-slate z0 against L2.21. The separate bank microbatch may differ from the FIT encoding. Record drift rather than replacing z0. Keep the same 100-step full Wo and lift schedule, shared encoder and budgets as L2.21; four queries per step, last two. Measure the bridge prediction on the exact same layout with actual dynamic codes, not a first-order surrogate. No checkpoint selection.

Primary: MSE of centered L(z) − L(t) across queries, removing the one global bias per model. Require Link <= .95 times zero, lower error than Center, Global and Shuffle with upper paired 95% bound below zero against Shuffle, and in-list nDCG@10 and strict accuracy at most .002 below zero. Report raw and centered MSE, private changes in L, and original graded scores. Bootstrap queries 4,096 draws seed 22001; not independent replications. No selection of controls. If failed, retire this bridge loss; do not test transfer. If passed, before scoring lock a new transfer protocol for all 1,138 remaining JP FIT queries including newly mined competitors exclusive to that pool, paired differences, known E retention, full residual pool, visitation, and original order against zero and all controls. Never advance on fit.
