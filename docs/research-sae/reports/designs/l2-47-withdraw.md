# L2.47: has refreshing competitors taught complementarity or avoidance?

[Refresh](../l2-46-refresh.zh.md) · [Earlier channel accounting](l2-39c-accounting.md)

One fixed offline account on existing out-of-fold predictions, not training,
selection, holdout or confirmation. Same 3,096 FIT questions. For both
Static and Refresh reconstruct the full D192 ranks from each sealed fold
and reproduce their scores and Anchor. No L2.39 readout or other bank.

Cross original vs trained semantic weights (S0, S1) with no words vs
trained words (0, W1). A = S0, B = S1, C = S0 + W1, D = S1 + W1. Assign
half each order of entry to the two channels. Also test E = S1 plus original
BM25 keys all scaled by one per-question multiplier matching the **exact
total learned lexical L1**. Unlike L2.39c, we can now separate allocation
within a channel from reducing its entire scale at exactly the same visits.
Use FP64 accumulation and known-positive nDCG@10 and R@100, same
paired component bootstrap, same split. No setting selected from outcomes.

- Primary word effect D minus B; allocation effect D minus E. Require
  nDCG lower > 0 for both and R@100 lower >= -.002 to claim useful
  allocation on the trained semantic scores. If D minus B is negative
  with upper < 0, stop assuming this head needs every lexical key.
- Compute B minus A, C minus A, D minus A, Shapley terms and the
  Refresh minus Static changes. Check per-question additivity to 1e-10.
  Report mean and p95 actual DF-work, lexical multiplier distribution,
  and whether B alone clears the original .005/positive lower bound
  and recall constraint vs Anchor. Do not turn an ablation into a
  validated policy. Learning with no lexical input is a **separate**
  experiment. Do not reroll gates or use unjudged pairs as labels.
