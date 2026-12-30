# L2.29a: dissent as a guard, not as a label

[Series](l2-series.md) · [L2.3a](../l2-3a-angle.zh.md) · [L2.14](../l2-14a-quantile.zh.md) · [L2.24](../l2-24a-spend.zh.md) · [L2.28](../l2-28a-conflict.zh.md)

Locked before training. L2.28 found positive net transfer on teacher-correct comparisons and negative transfer where the teacher disagreed, with gross damage on both. This does not identify individual mistakes at inference. No score mimicry, relabeling, privileged target queries, handpicked flips, or teacher-dependent online path. The new question is whether teacher dissent identifies exceptions worth **preserving** as a shared query encoder changes. Unlike [L1.203](../l1-203-masscurve.zh.md), train against all ordered pairs on already pruned supports. No mass transfers are chosen per candidate.

[What Score Distillation Transfers, v3](https://arxiv.org/abs/2607.11465v3) separates supervision from mining on its own dense panels; it does not establish that dissent is useful. [Robust Classification](https://web.mit.edu/~dbertsim/www/papers/Machine%20Learning%20under%20a%20Modern%20Optimization%20Lens/Robust_Classification.pdf) motivates a worst-case feature set. [FGSM retrieval](https://arxiv.org/abs/2301.10576) concerns adversarial training of neural retrievers. Here the perturbation is exact finite removal of one **change**, not deletion of an original posting, an attack on text, or a bound on test accuracy.

## Population and architecture

JP historical TRAIN A+B, 398 lists, 7,055 documents, 34,828 human strict pairs; same remaining 1,138 questions and 18,810 titles as L2.24, only after fitting. No DEV, seals, other locale, or new split. b01 canonical batch and lexical calibration, w01 WeMM with the same b01 lexical offset as L2.26. Only compute teacher margins for A+B. Roster, zero and Weight on the remainder must reproduce s2401 exactly. Retain Weight's hard document 75% per-row count and query 80% pre-cut DF budget, ties and skip rule in both pools independently. The 32,768 term statistics come only from documents in the corresponding index. No other query in a batch determines a query code.

Freeze mSlideOn, lexical scores and posting IDs. Fit a shared piecewise trilinear query head. Its inputs per surviving atom are its relative amplitude to the strongest retained query atom, log(1+DF)/log(1+N), and the coefficient of variation scaled by RMS (population standard deviation divided by RMS on positive pre-cut document weights). Three axes, four evenly spaced knots per axis. Tensor weights are nonnegative and sum to one. The 64 learned nodal **fractional corrections** live in [−.5,.5]; Scalar ties all of them. Multiply retained query weights by one plus the interpolated correction. FP16 round trip with a one-subnormal floor. No adjustment to the document code, additional postings or second pass at retrieval. Report actual query-feature storage separately from posting counts.

## Training intervention

For a strict pair oriented by human grades let b be the Weight hybrid margin and t the teacher hybrid margin. Every query has its own equally weighted mean over pairs. A warning is b > 0 and t <= 0: never ask the student to imitate the reversal. Shuffle warning flags among b-positive comparisons within each query and within each of four equal-count bins sorted by b (stable, seed 22901). Require at least 256 warnings and 256 changed flags. Scale b and all contributions by the global median positive absolute pair margin on A+B (one common fixed number). Let u_j be the change contributed by query posting j, the product of its original semantic margin contribution and the fitted fractional correction.

    clean update U = sum_j u_j
    robust update U = sum_j u_j − max(0, max_j u_j)
    risk = mean_query mean_pair softplus(−b − U)
           + mean_query_with_warnings mean_warning relu(−U)^2 / 2

This is convex before storage: U is the minimum of affine functions, both penalties convex and nonincreasing in U. The second term protects the incumbent margin rather than freezing the entire query. Human rows omit the penalty. No hinge when the warning is moving in the right direction. Optimization is not a certificate of global optimality. Same zero start, double precision, full batches Adam lr .03, 96 steps, box projection each step, average last 32 iterates. First 32 queries check oracle erasure, gradients, finite signals and absence of deployment leakage before full training. All six heads re-encode and score the full remainder regardless of fit. Save loss trace, coefficients and held outputs.

- Human: clean human logistic only. Robust: robust human logistic only.
- Alert: clean with warnings. Guard: robust with warnings, **sole candidate**.
- Shuffle: robust with shuffled warnings. Scalar: Guard tied to one parameter.
- zero is uncompressed; Weight is compressed with no head. No alternative winner.

## Locked decision

Report nDCG@10 and strict accuracy on human lists, repair/damage vs Weight, known E@100 over all 18,810 titles, actual combined visitation and counts; paired query intervals 4096 draws, seed 22001. Require Guard nDCG gain >= .001 vs Weight, lower paired limit > 0 vs Weight and positive point gains vs zero and each learned control. Require strict and known E changes >= −.002 vs both zero and Weight. Work and count must equal Weight, all below zero. Require less damage on the training warnings than Robust. Report warning-specific damage on the A+B training lists only, never re-mine with the held labels. If the robust loss cannot learn a material update, check the mechanism rather than tuning it. If controls tie or win, do not claim a teacher or robustness effect or use another locale as a second chance. A pass only allows a later independent study.
