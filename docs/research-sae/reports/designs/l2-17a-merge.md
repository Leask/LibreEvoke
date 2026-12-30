# L2.17a: is there transferable signal in two nearly orthogonal updates?

[Series](l2-series.md) · [Two-way training](../l2-15a-wins.zh.md) · [Frozen baseline](../l2-2-mechanism.zh.md)

Across the two training pools, parameter cosines for Wins are .05673 (Wo) and .03438 (lift); Stop .89792/.84010; Logistic .63018/.51282. This post-hoc observation is not evidence about utility. [Model soups](https://proceedings.mlr.press/v162/wortsman22a.html) motivates weight averaging; [task arithmetic](https://arxiv.org/abs/2212.04089) motivates contrasts, not assumptions that they transfer to retrieval.

## Before new scores

No training, scaling the corpus, teacher, new gradients, or tuning. Decompose only the two fixed L2.15 Wins updates on the remaining exposed JP FIT. Let A,B be additive updates from a common origin. Compare a single model at M=(A+B)/2 to zero, A, B, and **both** signs of D=(A−B)/2 scaled per layer to the norm of M. Equal endpoint radii imply M·D=0 up to roundoff. M is an average, not a proof of shared knowledge; an orthogonal difference control cannot establish causality. Use the mean of per-query metrics across signs, never the best sign or averaged retrieval scores. This is a diagnostic of whether noise cancellation deserves future training, not promotion of a failed arm.

Keep precisely all 1,536 FIT rows minus the 398 strict rows in A and B, including tied rows. Expect 1,138 queries, 18,810 documents and 783 strict lists. No per-market or per-question selection; no DEV, seals or online extra scoring. This reuses historical TRAIN data with prior calibration and prior experiments, not a new split for confirmation. Encode at the original b01 batch boundaries, using frozen padding peers only to reproduce token shapes. Keep only remaining rows in scores and retrieval pools. Check every frozen value against b01, Q64/D348. Reproduce original lexical scores, frozen scales, known-E retention and both channels of DF cost. Record both additive norms, pair cosines and same-sign fractions for all three training methods.

Mean must beat zero and the mean of A/B by .001 nDCG@10 each, paired 95% lower vs zero positive, beat mean of the contrast signs, strict accuracy and known E retention within .002 of zero. Include pooled posting count within 1.02 times frozen, mean and p95 visits not above frozen. Paired query bootstrap 4,096, seed 22001. If no benefit, retire arithmetic; don't vary coefficients, pick a sign, or pursue coordinate masks on this basis.
