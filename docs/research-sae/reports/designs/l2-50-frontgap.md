# L2.50: correcting the shape of head errors, not the global score

[Series](l2-series.md) · [Motivating result](../l2-49-feedback.zh.md) · [Prior folds](l2-44-background.md)

Before fitting. On unchanged h4901 D96 support and the 3,096 exposed
FiQA FIT queries, test one change: absolute score regression vs all-pairs
gap regression on **the same front**. The frozen teacher here is the
original, not pruned, D192 index. Not a claim that a better reranker or
human feedback has been learned. No new labels or access to any other
partition. Not a sweep of support sizes.

[Hofstätter et al.](https://arxiv.org/pdf/2010.02666) use teacher margins.
[Guo et al.](https://proceedings.mlr.press/v119/guo20h.html) motivate
weighting large inner products. Neither gives this static posting model.

1. Use the SemanticCap query and take the union of the top 11 from D192
   and the top 11 from Cut (positive scores, ascending document ID for
   ties, no inserted positives). Never read candidates at serving time.
   Target y is original score minus Cut. Let F have one column per
   posting group, summing retained contributions q_j d_j in that group.
   No query-specific or per-document parameters. Partition each document
   by within-Cut descending impact rank (1–8, 9–32, 33–64, 65–96; lower
   key breaks ties), original D192 DF fraction (<.001, [.001,.01),
   [.01,.1), >=.1), and the within-row quartile of relative h4901
   Add increment (ascending; ties by key). In total 64 groups.
2. Learn corrections θ in [−.5,.5] by box least squares. Equal weight per
   question. Point uses mean within-front squared error of Fθ−y. Gap uses
   the same error after subtracting its question mean. For m entries,
   this equals the sum of squared differences over unordered pairs
   divided by m². Sham applies Gap after random permutation of the
   **residual** y within each query, seed 25001 in FIT order. Same ridge
   .01 times the diagonal of the pooled training Point second moment
   for all arms, floor at 1e-12 on the diagonal before multiplying.
   No additional scalar, tuning or selection. Require numerical checks
   for group sums, loss identities, normal equations and bounded solutions.
3. Restore the exact t4602 five component folds. Freeze all out-of-fold
   parameters before reading gold for evaluation. Only other folds'
   **unlabeled** frontiers may influence a model. Statically replace each
   retained impact by FP16(d_j (1+θ_group)); keep lexical weights fixed.
   No inference-time lists, normalization, rereading or reranking.
   At full 57,600-document evaluation match h4901 Cut and WordCut per
   query, retain tie expectation and visits. Score both paths, reuse
   unchanged coefficients. Report fixed teacher top-10 vs 11th gap RMSE
   and raw RMSE, group weight and clipping diagnostics.
4. Primary Gap−Point and Gap−Cut on the semantic path. To advance need
   nDCG@10 improvement >= .001 and paired lower bound > 0 against both
   and Sham, smaller gap RMSE than Point and Cut. Require paired lower
   bounds >= −.002 on nDCG and R@100 vs D192 on both semantic and hybrid
   paths. Same 4,096 component bootstrap draws seed 23901. Preserve the
   >=20% count, mean and p95 savings on both paths. Paired intervals
   describe this feedback experiment, not uncertainty over training.
   If failed, retire this correction family, do not increase group
   count or try other widths on this split. A failure would not prove
   the support itself insufficient.
