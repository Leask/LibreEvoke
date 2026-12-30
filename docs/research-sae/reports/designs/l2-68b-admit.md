# L2.68b–c: transfer a list admission rule, not a document multiplier

[Series](l2-series.md) · [Training evidence](../l2-68a-credit.zh.md) ·
[Transfer inputs](../l2-39a-marginal.zh.md) · [Cost layout](../l2-67b-small.zh.md)

## Question and limits

Given an exact vector of per-key capacities, select a different set of
documents from the same inverted lists. Neither the impact of a retained
posting, the lexical channel nor the query changes. In contrast to
[L2.64](../l2-64-prior.zh.md) this does not multiply all scores of an
answer by one prior. In contrast to [L2.49](../l2-49-feedback.zh.md)
there is no post-deletion correction. Test on **existing FiQA FIT only**
after fitting on ANTIQUE FIT. Neither is new validation. Transfer of a
mechanism only; no reuse of reserved queries or opening sealed panels.

## Predeclared learner

Let I_j be the candidate documents with rank >32 for a contestable
semantic key j. A posting has nonnegative credit y from k6801. Sample
eight uniform rivals from the other members of I_j (with replacement)
for each nonzero row in the union of all three target variants. Reuse
exactly this sample for all three; zero-weight rows drop out. An
unjudged posting is not labeled negative; it can occur as a draw from
the background, including other credited rows. There is still a
judgment-exposure bias: this estimates observed credit, not relevance.

For a feature vector f and z = w dot f, minimize

    sum_{d,j} y_dj mean_r softplus(z_rj - z_dj) / sum_{d,j} y_dj
        + 0.001 ||w||^2 / 2.

For fixed j, the expected terms for an unordered pair with credits a,b
are proportional to a softplus(-u) + b softplus(u), u = z_a - z_b.
The derivative is (a+b) sigmoid(u) - a. For a,b positive, the minimum
is at log(a/b); for one zero only its sign is prescribed in the limit.
Thus without regularization or capacity limits it gives the order for
maximizing the *sum of observed credit* under the list quota. It does
not imply additive nDCG or optimal joint retrieval. Use this as a
falsifiable low-capacity approximation. Fit by L-BFGS-B from zero,
max 256 iterations, max absolute gradient <=1e-5. One seed 26802.

Raw inputs in fixed order: log impact, log document-local rank,
log document semantic L2, log maximum impact, log effective dimension
(sum of impacts squared as a whole divided by sum of squared impacts),
log(1 + lexical key count), log(DF/N) and the document's impact-weighted
mean log(DF/N), all measured on the **uncompressed** documents. Use
population standardization estimated with 131,072 uniform draws with
replacement from the contestable background on ANTIQUE, floor standard
deviation at 1e-6; clip standardized values to [-5,5]. Add interactions
of standardized log impact and log rank with each of the last six inputs.
No tuning, no IDs, no test normalization. Only relative logits matter
within a key. Freeze the three weights and scaling before opening FiQA.

## Transfer once, including negative controls

Use [L2.67b](../l2-67b-small.zh.md) inputs only: 3,096 historic FiQA
fit queries, 57,600 documents, original calibrated alpha, all terms,
Q64 and D192. Use first 32 keys per document, exact D96 per-list
capacity and native impacts. Order within free slots by decreasing:
- Rank (only candidate): logit trained with true rank loss;
- Shuffle and Grade: same fit and features, k6801 control credits;
- Impact: raw impact;
- Unit: impact divided by its document's semantic L2;
- Cut: negative position within document, exactly the original D96.
Break ties by better document-local rank then smaller document ID. Include
uncompressed Full. Report replacements vs Cut, row-length dispersion
and count of rows changed. Verify every key count against Cut, every
retained weight, all protected positions, and exact equality of each
query's posting visits among compressed arms. Serialize and read back
int32 CSC directory, uint16 absolute IDs (legal for this corpus), FP16
values including lexical channel. Compare bytes, mean and p95 DF work;
not end-to-end cost, no database or dense comparison.

Use Float64 accumulation with fixed FP32 query and retrieved FP16
weights; positive scores only, binary tie-expected nDCG@10 and R@100.
Check the first 32 query results for every method with independent
full sorting. Resample connected query groups as in L2.39, paired
4,096 draws with seed 26802. Count per-query wins/losses. No subsets.
Advance only if Rank improves nDCG@10 by >=0.002 and paired lower 95%
bound >0 over **every** other compressed arm, has a lower bound
>=-0.002 for nDCG against Full and R@100 against every arm, and reduces
both bytes and mean and p95 work vs Full at the exact controlled
cost. No selecting whichever control wins. On failure, retire this
credit + feature rule; inspect shared biases and count shifts, do not
retune on FiQA. Even success only warrants a new independent study.
