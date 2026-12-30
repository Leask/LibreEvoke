# L2.34: human supervision on calibrated within-key impact

[Series](l2-series.md) · [L1.50](../l1-50-calibrated.zh.md) · [L2.18](../l2-18a-curve.zh.md) · [L2.33](../l2-33a-bipolar.zh.md)

Before fitting. Do not fit more partitions, change the query encoder or use WeMM to generate new training labels. Ask whether a document's activation is **exceptional for that particular key**, not merely large across all coordinates. Fit both the semantic and lexical channels on actual graded comparisons. [DeepImpact](https://arxiv.org/abs/2104.12016) motivates learning document-side impacts. [SPLADE](https://arxiv.org/abs/2107.05720) includes weight saturation. Neither is evidence for the conditional percentiles here. Unlike L1.50 this is not position or numeric metadata. Unlike L2.18, do not regress all margins to a fixed magnitude.

## Fixed scope

JP historical TRAIN A+B and remainder as in s2401 and p3301. Reuse both unchanged references, plus direct WeMM from p3301. Use only A+B human grades to fit the new model. Preserve original b01 lexical statistics/calibration, Weight document and query support, document lengths, caps and query DF policy. Derive the following unsupervised column statistics locally within each of the two complete indexes. This is a static index experiment, not an online update strategy. No unknown negatives, DEV or other pools.

For each channel make three buckets by pruned document frequency divided by pool size (<1%, 1–10%, >=10%; exactly 1% goes to middle). Within each nonempty posting list sort the positive document values; for each tied set with l strictly lower and u lower or equal among n, take midrank (l+u)/(2n). Map to floor(3 times midrank). An all-tied key is in the middle. The lexical values are BM25's document saturation factor, without IDF. Save one positive multiplier per channel / frequency / local rank. Thus two equally large activations can be scored differently relative to their competitors. Refit neither the ranks nor the parameters from query popularity. Apply offline to single document impacts and round only SAE to FP16 through FP32, lexical factors to FP32. No tags or new keys at inference.

## Objective and contrasts

Form 18 score contributions per judged item, in original calibrated units. Sum them and verify the original score before optimization. For each training list normalize strict pair weights by their total human gain difference (0, .01, .1, 1), then give each list equal weight. Fit positive slopes by convex logistic regression of the preferred differences divided by a single weighted training RMS margin, plus .002 times the mean squared deviation of the 18 expanded slopes from their grand mean. Constrain slopes to [.05,4]. Use deterministic double-precision L-BFGS-B from ones, check the projected gradient. Divide all slopes by the average of the nine semantic slopes for encoding. This removes one arbitrary positive scale without changing continuous order. Require numerical invariance to a common positive change of units. The logistic fit need not improve nDCG.

- Mix: one scalar per channel. DF: separate frequencies only.
- Word: lexical frequency and rank, semantic frequency only. Atom: reverse.
- Sham: train on midranks permuted within each column preserving the histogram (PCG64 seeds 23401 semantic / 23402 lexical; 23403 / 23404 for remainder).
- Joint: both channels use their real ranks. Sole candidate. No tuning on other endpoints.

Check 32 complete training lists against independent rank counts and score sums before optimizing the full 398 lists / 34,828 comparisons. Require unchanged supports, per-query number of visits, no empty semantic queries; confirm both zero and Weight against p3301. Report all six arms on the entire remaining 1,138 lists / 18,810 titles, including known E exposure at 100 using the whole pool. No promoting controls. Joint must improve training nDCG, improve remainder nDCG@10 by >= .001 with paired bootstrap lower bound >0 vs Weight (4,096 query draws seed 22001), have positive point differences vs zero, Mix, DF, Word, Atom and Sham, and strict and known E differences >= −.002 vs Weight and zero. Direct dense is a reference only at this stage. A pass permits replication only; a failure rules out this particular coupled calibration. No repeated bucket, prior or bound selection. Measurement is on reused TRAIN, not full retrieval confirmation.
