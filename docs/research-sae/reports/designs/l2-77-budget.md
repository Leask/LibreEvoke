# L2.77a: does the cross-fitted projection survive half a document?

[Series](l2-series.md) · [Token](../l2-75-projection.zh.md) ·
[Matched control](../l2-75d-matched.zh.md) · [Admission](../l2-68-transfer.zh.md) ·
[Earlier retention study](../l2-64-prior.zh.md)

## Before scores

This is a cost test on the exposed 531 Bengali FIT questions, 243
components, full 297,265 passages. Not a second chance on Hindi. No
target score, model selection, additional training or access to seals.
No claim of causal attribution to individual token/atom pairing.
p7503 is immutable. Use only its out-of-fold Token and untouched Hybrid.
A previous different model in L2.68 lost to straight truncation and
L2.72 showed that lexical retuning can obscure attribution. Neither
change document admission with a learned score nor recalibrate BM25.

Cross two query readers (Hybrid, Token) and document supports (D192,
D96). At D96 keep up to 96 semantic impacts from stored FP16 D192 per
document by decreasing value, ties by increasing atom ID. Do not round
again, renormalize, remove lexical postings or change query keys. Reuse
the D192 query projection without fitting. Evaluate all rows, positive
scores, tie-averaged binary nDCG@10, R@100, top-10 judged coverage and
strict accuracy as in L2.75. Reproduce originals per question and all
four cells against a full sort for the first 32. Report actual nonzero
counts, per-query DF visits including lexical, mean and p95, and count
distinct hit documents. Do not infer latency, physical bytes or wins
versus dense from these. Hold CPU to one thread; no update to any run.

## Separating retention and background effects

For the Token reader let F = full and C = cut score vectors. Form
P with C on known relevant passages and F elsewhere, and N with F on
those passages and C elsewhere. These are label-dependent diagnostic
counterfactuals, never retrieval methods. Let Y be either ranking
metric. Allocate the total change exactly by averaging both orders:

    relief = ((Y(N)-Y(F)) + (Y(C)-Y(P))) / 2
    damage = ((Y(P)-Y(F)) + (Y(C)-Y(N))) / 2
    relief + damage = Y(C)-Y(F)

Verify nonnegative relief and nonpositive damage for nDCG and recall.
Unknowns are not verified negatives. Count known positive rows losing
all positive score or all semantic overlap. A loss with retained
support may still be an irreparable margin, not proof of recoverability.

## Decision

Paired group bootstrap with 4,096 draws, seed 27701, percentile 95%
CIs on question-weighted differences. Report the reader-by-cut
interaction, not just gains against the degraded Cut. On this source
only, call compression retained if Token96 vs Token192 lower bounds
are >=-.002 on both ranking metrics, Token96 beats frozen Hybrid192
and Hybrid96 by >=.005 nDCG with lower bounds >0 and R@100 lower
bounds >=-.002, while combined posting count, mean visits and p95
fall by at least 10%, with no per-query increase. This only licenses
engineering checks, never confirmation.

If the retention gate fails, use the following decision without
searching more caps: if the Token96 - Hybrid96 ranking benefit is
still positive with lower bound >0, and >99% of known positive
passages scoring above zero on Token192 do so on Token96, test
training against the actual compressed index, compared with the
unchanged post-hoc trim. Otherwise address missing support or the
document representation before another query-only training trial.
Keep the L2.76 code, weights and decisions independent either way.
