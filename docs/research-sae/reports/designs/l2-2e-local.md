# L2.2e: what the teacher would repair and break

Lock before local pair results. TRAIN only. [c01](l2-2c-factor.md) did not justify expanding conditional KL. [w01](l2-2d-dense.md) measures coverage only on errors, so this CPU check uses b01/r3 without needing the new dense outputs. It does not waive w01's gate.

JP FIT first 1,536 lists only. Frozen Q64/D348 + lexical from b01, exactly replay both FIT metrics. Exclude tied human grades and tied hybrid scores for directional decisions; report excluded strict hybrid ties. Use expected discounts at tied scores and one-based midranks. A pair must be separated by at most three midrank positions and have positive absolute nDCG@10 swap influence:

```text
w = abs(gain_i - gain_j) * abs(discount_i - discount_j) / IDCG
```

Normalize within each list, then average across lists. Split the weight into strict repair of frozen mistakes, reversal of previously correct preferences, and unresolved ties. Teacher ties keep the original order. Also report the strict repair fraction conditional on there being a frozen error and its paired difference against blank, with the same 4,096-draw list bootstrap. Controls: frozen lexical and matched semantic alone. The weighted net is diagnostic, NOT an additive prediction of nDCG. Separately pick only the maximal-influence pair in each list (original unordered index order for ties), blind to teacher outputs. When the alternative disagrees, swap the two scores and rescore the list with the original tie-aware metric. Include ineligible queries as zero for this one-swap estimate. Pair selection uses human differences, hence is never deployable. No selection on a teacher correction or on its margin. Save coordinates of every eligible pair for offline work, not texts.

Allow **only** an offline span diagnostic if the w01 coverage gate independently passes, there are >=128 FIT lists with eligible mistakes here, and the paired 95% lower bound of conditional local repair vs blank is positive. A nonpositive net forbids using the teacher as an order target; it does not rule out attributing evidence under human supervision. No weight update, DEV selection, reranking or score-KD expansion. If gated out, prefer human/dense residual tests. Do not prune ordinary/easy training pairs: [L1.250](../l1-250-influence.zh.md) found that optimizing only readily reversible preferences was worse across products. [L1.305](../l1-305-marginflow.zh.md) motivates measuring both harms and repairs.

[Margin-MSE](https://arxiv.org/abs/2010.02666) uses cross-encoder score differences on two passages, not the span intervention proposed here. Unlike copying a signed teacher margin, the design never treats a conflicting human strict pair as reversed ground truth.
