# L1.304: price document-score disturbance at allocation time

Do not train a veto or modify the L1.301 residual student. Original
TRAIN only. Reconstruct its priorities from the saved features and
coefficients. Use the two nonoverlapping L1.254 banks independently,
no labels. No tail, confirmation or replication data.

Normalize priority to within-query RMS one after centering. Sort by
priority then atom ID, first finding the smallest prefix with
capacity reaching the L1.220 one-sided movement budget L. Low side can donate;
use the remaining slots as recipients. To avoid starving donors of
choice, extend the donor side to the largest prefix reaching at most
half the total capacity (or the first prefix reaching L if larger).
Both sides must keep capacity >= L. Keep the same partition for all
arms; unpriced movement must reproduce the original greedy delta.
Each integer unit k (starting at 1) on slot i has marginal utility

    sign * priority_i - price_i * (k - .5) / cap_i.

Pick L largest increments on each side, break ties by increasing
atom ID then unit. This is exact given the partition. Score risk is
a surrogate, not full covariance: take the document variance V of
each atom including absent zeros, normalized by the mean on the 64
slots and shrunk halfway to one. This is a capacity-normalized
quadratic price. Compare A/B, price one (spreading), two fixed
within-query permutations, greedy and no movement. All moving
arms have equal mass, FP16 and support. No document change.

Replay 32 ordinary queries and 16 reversal episodes before all 2048
and 314/404. On the first 32 ordinary queries additionally measure
exact score-delta variance, including covariance, on the opposite
bank. Do not use it for selection. Report all ordinary and paired
hybrid outcomes as in L1.301. Require BOTH bank versions in BOTH
markets: better nDCG and no lower ordinary strict accuracy than base,
better dual wins and net and no lower private accuracy than base;
at least greedy nDCG with greater private accuracy; strictly better
ordinary nDCG and no fewer dual wins than uniform and respective
permuted prices. Failure stops this allocator; no tuning of price.
No online product input or reranking.
