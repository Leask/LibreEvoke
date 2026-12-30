# L2.11b: learn teacher direction without common grade or scale pressure

[Series](l2-series.md) · [L2.11a](../l2-11a-rank.zh.md). Diagnostic of learnability, not a replacement for human supervision. Same JP TRAIN rows, dynamic Q64/D348, zero initialization, two unrestricted direct matrices, 50 cumulative linearized updates and radii as r1101. Use all 199 lists once. No evaluation on DEV. No new teacher calls.

## What differs

Let H subtract the item mean separately within each human grade of the list. Use **negative cosine between H z and H t**, for z equal to the actual lexical plus sparse scores, t the projected WeMM Order teacher. Differentiate through centering and the norm. Use zero value and zero gradient for an exactly constant centered vector, count such cases. For nonzero vectors the score gradient has zero sum per grade and zero inner product with H z. Thus first-order updates in unconstrained score space neither ask for grade offsets nor global within-grade scaling. Shared weights, quantization and changes in hard support need not preserve that property after a step.

Compare True, Shuffle (the exact within-grade Permute of L2.9b), and Reverse (negate Order after centering). Identical teacher power and exposures. No grade mean target or human replay term in this single-mechanism trial. This is not L2.3a's normalized human ranking, L2.8b's projected human gradient at initialization or the Qwen within-grade softmax of L2.2. The derivative now depends on a specific teacher ordering throughout training. Directly test whether it can move rank, rather than small differences of two variance components.

## Locked tests

- Primary is within-human-grade strict teacher pair accuracy, ties half, only projected teacher strict pairs, per list then equal-weight over all 199 (empty=.5). Evaluate against actual Order for every endpoint, including r1101 FreeGrade and FreeOrder, zero, C. Verify the previous readout and all frozen scores. Require True >= .005 above **each** of Shuffle, frozen and FreeGrade, positive paired lower bounds vs Shuffle and FreeGrade, and True > Reverse. Also require cosine to Order better than Shuffle. Use 4,096 paired list draws with seed 22001. Record all controls, fractions of fixed and broken pairs, human nDCG@10 and strict accuracy. No dropping constant lists.
- Require human nDCG@10 and strict accuracy >= frozen minus .002. Both gates required to proceed. If passed, lock a separate human transfer check on the remaining exposed FIT lists 256:1536 **before** scoring them. If failed, do not chase within-grade proxies, test the availability of supervised evidence across a broader set of human comparisons instead. A gain here is teacher fit, never a new retrieval result.
