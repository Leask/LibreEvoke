# L1.8: evidence versus scorer versus distillation

Fixed replay, not a new blind test. No new retrieval, model download,
posting change or production reranking. Freeze before fitting. Qwen
inference can run before this protocol: it receives no labels.

## Inputs and decisions

Use the identical 20 retrieved candidates from L1.7. Use the first 1,536
L1.7 ESCI FIT queries (where teacher scores already exist) for **all**
fits and normalizations. Use all previously exposed ESCI, WANDS and
TREC pools for replay only. The two product datasets and judged-pool
passage task are distinct; do not average them. Never use test masks
or grades to choose moves. Scores for WANDS and TREC were frozen in
L1.6. Use the same Qwen3-Reranker-0.6B revision and prompts on ESCI.

Question 1: does joint title scoring add evidence beyond inexpensive
title features? Primary contrast: human-fitted L+Q vs human-fitted L,
where Q is the per-query standardized yes/no logit gap, L is XA plus
local token matching. Require positive paired 95% lower bound on ESCI
nDCG@10 and a positive judged-order component of the difference.
Transfer must be assessed separately. Q-only direct ranking and a
bounded Q correction are diagnostics. Direct Q is not cost matched.

Question 2: is new text needed? Only on ESCI, compare L plus brand/color,
L plus bullet points, both (C), and C+Q. The teacher sees the title
only. These contrasts measure lightweight field access, not the value
of feeding a longer prompt to Qwen. Use full title as stored in L1.4,
first 800 bullet characters; no product IDs, label-derived vocabulary
or category rules. Controls: XA alone, XA plus Q. Text features use
soft character matches, order, proximity and numeric context. Report
short (at most two tokens), numeric and other query slices as descriptive
statistics, not independent claims.

Question 3: can Q be removed at inference? For X (XA), L and C test
human-only H, teacher-only T, H+T and H+B. B imitates the initial
hybrid instead of Q. Compare H+T to H and H+B, not just to no move.
Require positive paired lower bounds on both ESCI contrasts, a positive
judged-order improvement over H and no mean loss on transfer for L.
Require a separate unseen replication before any adoption.

## Matched fits

Use deterministic closed-form linear margin regression with an L2 penalty
of 0.01. No parameter search. Center features within a query, scale by
FIT RMS with a floor of 0.1, and clip to +/-5. Human margins are
differences of ESCI linear gains within judged rows; teacher and
baseline imitation use all 20 documents and query-standardized targets.
Normalize each objective's average target variance to one. Normalize
within each query before averaging, including tied grades; skip slates
with fewer than two eligible positions. Averages of centered squared
errors equal half the mean squared error on all ordered pair margins
including self-pairs. Mixed objectives average the two risks equally;
they never modify the human labels. See
[Margin-MSE](https://arxiv.org/abs/2010.02666); this is a linear probe,
not a retrained encoder. Match FIT pair-gap RMS to 0.126 before adding
a correction to the original score. Use ordinary OLS normal equations
with ridge regularization, no stochastic replicates. Save all coefficients.

## Checks

Use unchanged full IDCG, original Recall@10 conventions, and a paired
4,000-draw query bootstrap. Reproduce L1.7 judged-order vs slot accounting.
Compare X/L/C supervised and online signals, and direct Q, on **all**
close initial pairs (i < 10, j > i, initial gap < .5). Define consensus
by both frozen D and XA mean residual rankings agreeing. Only after
ranking, compare graded unequal pairs with both judgments. Count shared
errors fixed *and* correct decisions lost, plus a discount-weighted
diagnostic; pairs overlap, do not interpret this as realized nDCG.
Report whether T copies Q's within-query margins on held-out examples.
Inspect TREC years independently. No score tuning on replay. Do not
train another large model on an unverified signal.
