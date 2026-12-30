# L2.18a: does a common document impact curve transfer across markets?

[Series](l2-series.md) · [L1.56](../l1-56-response.zh.md) · [L2.3c](../l2-3bc-cost.zh.md) · [L2.15a](../l2-15a-wins.zh.md) · [L2.16a](../l2-16a-gap.zh.md)

This human-only branch is independent of L2.17. No teacher inference, new corpus, query masking, learned atom IDs, split IDs or change to mSlideOn. [Static pruning](https://arxiv.org/abs/2304.12702) and [AdaSparse §4.2](https://arxiv.org/pdf/2610.02572) motivate distinguishing thresholding and learning. Unlike that work, the threshold below is an unlabeled statistic, not fitted per term. This is a test of whether shared nonlinear evidence calibration is worth training, not an assertion that pruning is new.

## Before execution

Use only b01 exposed JP and ES FIT, 1,536 lists each, unchanged Q64, D348 and D271, lexical terms and published local scales. Train the new coefficients on JP and apply unchanged to ES, and vice versa. Both indexes and original calibrations have seen their respective FIT data. This conditional transfer of a new rule is not an independent evaluation. No trainee selection on DEV. No unjudged negatives.

For atom j use the document RMS t_j including zeros. It equals active RMS times sqrt(DF/N); this raises the bar for broadly present features. Retain d > t strictly. Thus every retained item has above-average squared activation for that atom. This is not a bound on relevance. Share two coefficients per original DF bin (<=2%, <=20%, higher; reuse the breakpoints of L1.56). For a surviving posting encode

    f(d) = a_g (d − t_j) + b_g t_j

The first component is excess strength and the second is a common membership credit. Hard rejection at the threshold. Positive coefficients [0.5,2] preserve order and support, with a single FP16 value folded into each retained document posting, normal dot product at inference. Document compression only; no per-document renormalization. Report and fail the nonempty check on any empty documents, not silently restoring them.

- zero: uncompressed. Raw: same rejection, a=b=1. Linear: per-bin a=b learned. Curve: both parameters learned. Sham: same as Curve trained on a single within-list permutation of human labels (seed 21801 reinitialized per market, include all lists). Never a candidate.
- Use the unrounded six sufficient score contributions divided by b01 semantic scale and a fixed original lexical offset. Fit all strict human pairs to minimize mean squared error to a unit positive margin, equal query weights; no free intercept. Closed convex box-constrained least squares; deterministic FP64, require projected-gradient infinity norm <1e-7. Verify decomposition vs Raw before learning. Evaluate all models after FP16 round trip, with identical compressed support and work. No hyperparameter search.
- Primary: Curve nDCG@10 at least +.001 vs Raw, Linear and Sham on the two-market mean, positive vs Linear in each and paired 95% lower >0 vs Raw in each. Require nDCG and strict lower bounds vs zero >= −.002 and known-E@100 within .002 of zero in each. Report complete FIT-pool known-E and touched-document coverage, not full corpus recall. Paired slate bootstrap 4,096 draws seed 22001. In each market require combined posting count <=90%, mean/p95 visits <=70% and distinct touched documents <=90% of zero. These are model-side quantities, not a claim about physical disk or latency. If failed, do not sweep RMS, grade weights, bins or box. Separate support failure from score transfer or insufficient work reduction in the report.
