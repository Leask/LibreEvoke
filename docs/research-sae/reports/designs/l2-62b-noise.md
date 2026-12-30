# L2.62b-d: transfer rather than fit

[Panel](l2-62a-transfer.md) · [Fit-only experiments](../l2-61-full-fit.zh.md) · [Series](l2-series.md)

Lock before competition scores. New students only. Within each of five
source-balanced folds, fit the L2.54b lexical scale on the other four,
freeze each question's original Hybrid, tau and 16 opponents as before.
Original known positive IDs, no grade imputation. Top opponents are
unjudged, not verified negatives. Original D192, lexical scores, Q64
support and mass. Use the L2.54 projected minimum score change for
the shared training label. Do not use held slates or their labels in
fitting. Restrict readout to after all 20 heads freeze.

Hypothesis: excellent per-example fits can depend on cancellations of
unreliable atom contributions. Inspired by [Wager et al.](https://arxiv.org/abs/1307.1493),
apply independent inverted dropout **only to the correction** in
training, never to the frozen baseline, stored postings or inference.
For a fixed document let a_j=(new_j-old_j) d_j / tau and y be the
target logit change. With independent z_j in {0,2}, equally likely,
E[(sum z_j a_j-y)^2] = (sum a_j-y)^2 + sum a_j^2 by independence.
Use the analytic expression, exact for squared error without assuming
that the encoder is linear. Average over valid slate entries then over
queries. No sampling, tunable penalty or new optimizer schedule.

* Plain: original L2.61 direct score fit.
* Robust: include the exact variance term.
* Identity: Robust on the same frozen DF-deranged codes as i5801.
* Displaced: Robust with L2.54 Sham labels (background shifts permuted
  within each training question, positives untouched).

All use centered outputs, full batch L-BFGS as locked in L2.61, same
seed 25401, width, initialization and four source folds for training.
Report fitting errors and variance separately. Compare once with no
refit. Reconstruct predictions exactly, verify sparse CPU anchors and
document scores, equal support, equal visits and conservation of mass.
One-pass sparse retrieval on all 233,009 documents. Report nDCG@10
and Recall@100 separately and equally weighted across the two domains.
Include Lexical, Semantic, Hybrid, and all learned arms. Paired query
component bootstrap by domain (4096 draws, seed 26201). Count previously
solved and conflicting examples, both wins and losses. No new selection
using these questions; old TRAIN overlap remains a limitation.

Require Robust nDCG >= .005 better than both Semantic and Hybrid and
>= .002 better than each of Plain, Identity, Displaced, all five paired
lower bounds positive. Require paired recall lower >= -.002 against both
Semantic and Hybrid, neither source worse than Hybrid by over .005 nDCG,
and no work increase. No claims from solved retention alone or recovering
a Plain regression. Stop this branch on failure, don't change the noise
rate, loss weights, number of steps or representation on the panel.
This is not independent evaluation, dense comparison or a cost win.
