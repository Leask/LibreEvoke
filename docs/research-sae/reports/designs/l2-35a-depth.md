# L2.35: teach retrieval depth, not the identities of unjudged negatives

[Series](l2-series.md) · [L2.25](../l2-25b-transfer.zh.md) · [L2.30](../l2-30a-tokenflux.zh.md) · [L2.34](../l2-34a-keyrank.zh.md)

Before rank extraction and gradients. Local graded pairs cannot identify the position of their slate in the entire corpus: an arbitrary additive shift of all its scores leaves the pair objective invariant. L2.25 tried a mean score gap to 16 outside titles. Instead distil where **each judged item** sits among all other titles outside its slate. No document gets a new relevance judgment. Ranking pressure can still displace genuinely relevant unknowns, so measure known E, never claim complete recall. [Patel et al.](https://arxiv.org/abs/2108.11179) motivate smooth ranks and large comparison sets, not the conditional teacher objective here.

Only historical JP TRAIN. Fit A+B 398 / 7,055, remainder 1,138 / 18,810 for exposed mechanism transfer once. No new titles, reranker, external pool, DEV or seal. Use single-pass dynamic mSlideOn query updates, b01 lexical statistics, unchanged s2401 Weight pruning in both pools, frozen documents, same layout and 100-step optimization as g3001. Reuse its Human adapter and saved remainder queries after hash and score checks. Direct WeMM cosine, not mixed, is the offline teacher. Reuse p3301 anchors. No online teacher, lookup or second pass.

## Objective

For item j in the rated slate of q compute r = log(1 + number of outside scores strictly higher + half the ties). Hold query fixed. D = r(WeMM) − r(Weight), per rated product. A positive D requests a worse rank, so this is not a trick for maximizing exposure of every judged item. Approximate r for gradients by replacing the comparison with sigmoid((outside − own)/T), including gradients to both scores. Fix T per training query to max(1e−4, (50th − 200th outside score of Weight)/12). Match **change** in smooth log rank from frozen Weight to D via mean smooth-L1 (beta 1). This cancels the starting smooth-vs-hard bias without claiming that the local derivative is exact. In addition to unit mean strict human pair softplus use .5 times this auxiliary term per list. Teacher and all targets detached. CPU FP64 ranks and targets, CUDA FP32 scores with regular FP16 sparse codes and the same projection radii as g3001.

- Depth: D as defined. Sole candidate.
- Grade: average D within each grade of each query. Controls the amount of generic exposure shift per grade.
- Sham: permute D within the same groups (PCG64 seed 23501, list order, ascending grade). Preserves histograms, destroys individual instructions where possible.
- Human: reuse g3001. Weight, zero and direct WeMM are references.

Check all frozen query encodings, teacher and Weight slate scores and 32-query exact count replay against sorted searches before learning. Check nonzero finite auxiliary gradients in both query layers. Freeze all states before scoring transfer; preserve optimizer traces, rank instruction counts, adapter files and actual used support. Measure mean query-level absolute error of hard log ranks to WeMM on fit and transfer; use same denominators. Non-smooth target improvement is not sufficient.

## One decision

Require Depth to reduce that error vs Weight, Grade, Sham and Human on fit and remainder; require known E@100 gain >= .002 with paired lower >0 vs Weight and positive vs all three trained controls on remainder. Also require nDCG@10 gain >= .001 with paired lower >0 vs Weight, positive vs zero and all three trained controls, and strict plus known E differences >= −.002 vs zero and Weight. Keep posting count equal to Weight, mean and p95 visits <=1.02 × Weight and zero empty semantic queries. Query paired 4,096 draws seed 22001. A pass allows replication only, not inference about full retrieval. If failed, stop this depth objective without changing temperatures, ranks, controls or dose. No promotion by choosing controls. Record changed keys because L2.31 found substantial support churn.
