# L2.24a: train both support decisions under a budget, before scoring

[Series](l2-series.md) · [Query masking](../l2-16a-gap.zh.md) · [Allocation](../l2-19a-allocate.zh.md) · [Post-hoc refit](../l2-20a-joint.zh.md) · [Sham results](../l2-21a-groups.zh.md) · [Reversals](../l2-23a-intent.zh.md)

The random-label controls in L2.21 and 23 moved cost and margins. They are not evidence that random training works. Stop changing classification losses. Can a small, shared **selection policy** learn which evidence to retain on both sides, including correlations induced by sharing a query posting between competitors? No rescaling after selection, no candidate feature at serving, no cross-encoder at inference. Model is an additional sparse support head on the frozen mSlideOn codes, not a new backbone. Unlike L2.20, support is learned and the uncompressed score is not necessarily the training target.

[Adaptive Sparsity Optimization](https://arxiv.org/pdf/2610.02572), §4.2 eqs. 6–7, uses separate query and document cutoffs and smooth thresholding in training. We instead solve a weighted spend constraint inside the gradient and train on the expected pair error including mask variance. [DF-FLOPS](https://arxiv.org/abs/2505.15070) motivates including DF, not the following estimator.

## Locked intervention

Only b01 historical JP FIT. Use L2.21's A+B, 398 training queries and 7,055 titles with 34,828 strict preferences. Score **all** remaining 1,138 and 18,810 titles as in vm1701. IDF and the original scales fixed. Compute DF and nonzero RMS from each local document collection (train, remainder) separately. Do not read target queries for any corpus statistic. No DEV, tail, ES, or held-out data. Treat this as a screen. Only if passed, evaluate the frozen rule across a second market and test actual execution costs.

For each role learn two coefficients, initialized zero. Priority is log weight plus those coefficients times log(1+DF) and log(nonzero RMS), respectively. Exclude terms absent from the documents. The soft mask is sigmoid(4 times (priority minus a row-specific offset)). Solve for the offset so sum(price times probability) equals fraction times sum(price); queries pay original local DF (80%), documents pay 1 (75%). Use implicit differentiation through the constraint: for h=p(1−p), d offset = sum(price h d priority) / sum(price h). Check finite differences. Deployment simulation: keep documents' highest priorities to floor(.75 n), minimum one; query slots in priority order while their original local DF fits the remaining floor(.80 total) allowance, skipping oversized atoms. Break ties by lower ID. Count actual visits against the reduced documents plus all BM25 visits; no compensation, no reading a matched document to change a query.

In training only, posit independent Bernoulli inclusion at each nonzero posting, using **one** query mask across items. For one atom with query inclusion r, two document inclusion probabilities p and t and unthinned nonnegative semantic contributions u and v (including scale), the random difference is Bq (Bi u − Bj v). Its mean is r(pu−tv); variance is

    r [p(1−p)u² + t(1−t)v²] + r(1−r)(pu−tv)².

Sum means and unchanged lexical margin. Mean squared error against a fixed target equals squared mean error plus sum of variances. This is exact for the stated random masks, not for the final deterministic cap. Verify by enumeration. Each training query weighted equally, all strict pairs equally within query. Fit 32 full-batch Adam steps at .05, no selection or retries, each coefficient clipped to [−1,1].

- Joint: orient each strict human pair, use max(original hybrid margin, 0) as minimally repaired target. Correct gaps preserved; wrong gaps targeted at a tie, not a fabricated positive margin.
- Copy: original margin, no orientation correction. Same edges and masks.
- Sham: swap orientation by independent random signs on the same edges with seed 22401. Not another valid graded list.
- Split: Joint, but replace the shared query variance term by r(1−r)((pu)²+(tv)²). Tests whether cancellation matters.
- Weight: coefficients zero without training. Also replay unthinned zero. No control can become the candidate.

Require all training arms finite and hard scoring aligned with the original zero. Primary paired per-query nDCG@10 with 4096 draws, seed 22001. Require Joint >= .001 above Copy, Sham and Weight with positive lower bound vs Copy, positive vs Split, nonnegative point gain and lower bound >= −.002 vs zero. Strict accuracy and known E@100 changes >= −.002 vs zero. Combined posting count <= .9, mean and p95 visits <= .85 of zero; no empty query vectors. Measure touched-document counts separately. If failed, report if hard masks coincide despite soft improvement; no search over temperatures, spend or target gaps. No claim of final retrieval success on this screen.
