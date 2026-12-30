# L2.79: can retained keys carry the missing document contrasts?

[Series](l2-series.md) · [Diagonal](../l1-1-text.zh.md) ·
[Risk](../l1-306-crossrisk.zh.md) · [Selection](../l2-24a-spend.zh.md) ·
[Source](../l2-75-projection.zh.md) · [D96](../l2-77b-refit.zh.md) ·
[Storage](../l2-78-mixed.zh.md)

## Scope

One source diagnostic, no tuning or target readout. Not another test
of document truncation. Keep the D192 document index, BM25, the frozen
Hybrid and cross-fitted Token from p7503. Use all 531 exposed Bengali
FIT queries, 243 groups, 297,265 passages, original FP64 ranking,
positive-score and tie protocol. Never inspect Hindi for this study.
Neither teacher nor candidates are needed at serving time.

An unlabeled inventory before design found that the 1,024 highest-DF
semantic keys account for 53.78% to 97.03% of combined visits on these
questions, median 87.18%. Keep all other terms untouched. Bound the new
metadata to a 1024 by 1024 FP32 correlation, FP32 scales, 32,768 int32
slot IDs. DF is already recoverable from offsets. Count this overhead.
The goal is to reduce posting visits, not to claim a latency win.

## Hypothesis and allocation

L1.1 used a diagonal pricing rule. L1.306 did not show selective
protection by full covariance in small same-query product groups.
Here the *correction*, not only the price, uses correlations from the
whole document corpus. The idea is related to the constrained quadratic
step of [OBS](https://proceedings.neurips.cc/paper/1992/file/303ed4c69846ab36c2904d3ba8573050-Paper.pdf)
and weight reconstruction in [SparseGPT](https://proceedings.mlr.press/v202/frantar23a.html).
These studies do not validate ranking quality. Unlike
[block-max pruning](https://research.engineering.nyu.edu/~suel/papers/pulse-sigir24.pdf), dropping query
keys is approximate and can change any rank.

For a query take the active submatrix R of document correlations
including implicit zeros. Form standardized impacts z = q * std(D).
Minimize (u-z)' H (u-z) over retained slots with H = R + 0.01 I.
Without ridge the population quadratic is half the expected squared
perturbation of a two-document score gap for uniform IID draws.
An omitted query constant does not protect the positive-score boundary.
It is also not a guarantee about the head of a ranking.

Given the inverse P on free coordinates and the current unconstrained
optimum u, removing i costs u_i^2 / P_ii. Subtract u_i P[:,i]/P_ii,
downdate P by the Schur complement and exclude i. Greedily minimize
loss per min(DF, remaining saving) until at least 10% of the original
combined visits are saved, breaking ties by lower atom ID. No assertion
of global optimality. If infeasible remove only eligible keys. For
positivity shrink the final correction towards the uncompensated mask
by the largest common factor leaving >=10% of every retained original
weight. Report frequency of shrinkage. Never compensate from lexical
or newly introduced keys.

## Locked readout

- Primary Joint: full selection and compensation. Mask: same keys and
  original surviving values. Diag: diagonal selection and no correction.
  Refit: Diag's keys compensated under the same full H. Same support
  means exactly matched visits within each pair, not between selectors.
  For both paths verify free optima against an independent direct solve.
- Check the original Hybrid and Token rows against p7503, verify
  independent full sorting on 32, check 256 and all rows. Reject drift.
  SHA the new input statistics, weights and output tables. Report
  nDCG@10, R@100, judged coverage, strict pair accuracy, retained
  support, mean and p95 visits, and population distortion with and
  without compensation. 4,096 component bootstrap draws, seed 27901.
- Joint alone is eligible: both work ratios <=0.9 vs Token, paired
  lower bounds >=-.002 for nDCG and recall vs Token, and nDCG gain
  >=.005 with lower bound >0 vs Hybrid. Additionally require positive
  lower nDCG bounds vs Mask and Diag to support the added complexity.
  Report the Refit contrasts regardless. Passing only licenses a
  separate CPU benchmark including encoding overhead and independent
  testing. Failure forbids retuning the budget on this panel.
- If distortion falls but ranking does not, stop pricing by unconditional
  variance. Inspect real competing contrasts, not more covariance sizes.
  Another arm cannot replace Joint post hoc. No result counts as
  confirmation, direct evidence of better latency or a trained model.
