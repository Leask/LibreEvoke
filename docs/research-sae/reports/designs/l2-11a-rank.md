# L2.11a: can the two edited matrices learn identity at a matched norm?

[Series](l2-series.md) · [Why this question](../l2-9b-order.zh.md) · [Do not train on the shared bank](../l2-10a-shared.zh.md)

**Mechanism only.** L2.9b reduced the error of grade means and within-grade residuals without beating two identity-free controls even on FIT. [Biderman et al.](https://arxiv.org/html/2405.09673v2) describe a learning/forgetting tradeoff in other tasks; [theory](https://arxiv.org/abs/2605.19018) allows advantages of small ranks when corrections have low effective rank. Neither decides this retrieval problem. Do not revive [failed Qwen deletion](../l2-2e-local.zh.md), L1.262 token sensitivities, or a new competitor threshold.

## Locked intervention

Take exactly x901's 199 strict FIT rows, same order and batches of 4 (last 3), one pass. Same WeMM projected scores, Permute and Grade, .5 variance loss per slate, calibrated lexical offsets, hard dynamic Q64/D348 and original pretrained mSlideOn. For each of those three targets, fit **direct additive corrections** on the same last Wo and head lift matrices. All other parameters stay frozen. No random reinitialization of the backbone or extra online feature. No DEV evaluation yet. Reproduce all frozen scores exactly before starting.

At step t, add the minibatch mean gradient to each layer's accumulator G. The next correction U maximizes agreement with −G on a Frobenius ball of radius R t/50 subject to either rank <=4 (R4) or no rank restriction (Free). For nonzero G this gives

    U = −(R t/50) P(G) / ||P(G)||_F

by Cauchy–Schwarz in the best singular subspace, where P keeps four leading singular components or is the identity. Use zero for a zero direction. The fixed layer budgets R = (.1769312, .15762156) are the effective endpoint norms of x901 Order, not selected here. One schedule for all six cells. Record retained squared energy of the R4 projection and effective endpoint spectra. This measures rank under one shared cumulative-gradient rule, not full-model tuning. The original factorized AdamW run differs in parameterization, trajectory and optimizer; a Free vs x901 gap alone cannot isolate rank. Equal parameter displacement does not imply equal logit change.

## Readout and decision

Run R4 then Free, each Order, Permute, Grade. Score all final states against **the same real Order target**. Per slate decompose half centered error variance into variance of grade means and mean within-grade variance with item-frequency weights; average slates equally. Report human strict accuracy and nDCG@10 too. No picking epochs. Preserve all six endpoints for audit, no artifacts in git.

- Primary: Free Order must lower mean within-grade error by >=1% relative to **each** Free control, and have positive paired lower bound for control minus Order vs Permute. Use the established 4,096-query bootstrap, seed 22001. Require lower total error than both controls and frozen. Do not pass a teacher target just by improving grade means.
- Call this evidence for a rank bottleneck only if the improvement vs Permute (within-grade error units) is larger under Free than R4 with positive paired lower bound. This is a separate interaction, not a substitute for actual fitting. Also report R4's direct comparisons.
- Transfer screen only if Free passes the primary and human FIT nDCG and strict do not fall more than .002 vs frozen. A passed screen still needs a separate lock before encoding development queries. No evidence of independent generalization here. If it fails, distinguish common movement, insufficient identity, and opposing human grades; no rank or radius sweep. If the first four queries, precision, or locked inputs disagree, stop for integrity, not for scientific rejection.
