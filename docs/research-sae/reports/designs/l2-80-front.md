# L2.80: learn the missing contribution on real competitors

[Series](l2-series.md) · [Source](../l2-75-projection.zh.md) ·
[Global discrepancy](../l2-79-reduce.zh.md) · [Mass vs order](../l2-45-mass.zh.md)

## A different training signal

Global document variance is cheap but it protected mostly irrelevant
gaps in the sense that the objective improved without ranking evidence.
We do not know which documents caused the reduction. Instead, teach a
bounded shared compensation head from unlabeled *competitive* gaps.
Related motivation: [Margin-MSE distillation](https://arxiv.org/abs/2010.02666).
Here the teacher is the stronger uncompressed same-fold student, not a
second-stage service. No new negatives, human targets, GPU or new data.
The model is not expected to beat its teacher from imitation alone.

Use all 531 previously exposed Bengali source questions and the original
243 groups / five fixed folds. For each fold use the frozen p7502 Token
matrix of that fold for both training and held rows. Never give a
training question the prediction of a teacher trained on its held fold.
Recompute L2.79 support using the original correlation and elimination,
not its compensated values. Preserve the entire lexical contribution.
Require identical held Token and Mask queries, tables and DF-work as
before. No other split or calibration. No Hindi inputs.

## Competition and loss

Freeze the union of the top 64 documents under Token and top 64 under
Mask for each training question. Use score descending, ID ascending.
Exclude the whole judged bank of all 531 topics from mining in every
fold; use the same remaining pool for all topics, never assign them a
negative label. Compare random without replacement from the same pool
excluding the union, exactly as many as in the union. Seed 28001 plus
fold. For held questions use the union only for error measurement, not
for adaptation, ranking or choosing a checkpoint. Final retrieval is
on all documents, including excluded ones.

Let X be document contributions of the surviving semantic keys with
zeros in removed positions, and y the sum of removed contributions.
Center each column and y over the selected documents. Fit Xr to y by
squared error divided by the sum of squared centered individual
contributions over **all** original semantic keys. Average over queries.
Equivalently this matches the missing pairwise gaps on the whole union:
sum over all unordered squared differences equals n times the centered
sum of squares. No missing-contrast normalization or division by a tiny
teacher margin. A completely constant design is a zero-loss row.
Store one Gram and RHS per question during fitting only.

Build m as the mean of the removed unit atom directions weighted by
their original Token weights. The head predicts r_i = e_i' W m for
each surviving semantic atom i and scores with w_i * (1+r_i).
Lexical terms are unchanged. Bound spectral norm by 0.25 to ensure
positive support and <=25% relative change. Train from zero with
32 exact line-search Frank-Wolfe steps or gap <=1e-10 on the mean
quadratic with Frobenius penalty ||W||^2 / (2*128). Report convergence
rather than assuming optimality. No new document posting or online
candidate access. The only incremental matrix is 128 by 128.

- Front is the only candidate.
- Random uses the same features on the size-matched random sets.
- Wrong rotates the omission vectors by one among training questions
  in fixed index order. Use the true omission vector for held inference.
- Keep Token, Mask and Hybrid references, report the original Joint
  separately. No control can replace Front.

## Decision before scoring

Check 32 topics against independent full sort, reproduce 256 and all
baseline rows. Verify masked weight identity, training/held isolation,
no judged-bank or random/front overlap, no change to posting work,
and bounded multipliers. Independent direct checks for compressed
quadratics. Save code, feature and coefficient hashes, training and
held error, nDCG@10, Recall@100, judged coverage and strict preferences.
Paired 4,096 component bootstrap draws, seed 28001.

Only proceed if Front reduces held mean normalized competitive error
by >=10% vs Mask, paired nDCG lower bounds >0 vs Mask, Wrong and
Random, nDCG gain vs Hybrid >=.005 with positive lower bound, nDCG
and recall lower bounds >=-.002 vs Token, and mean and p95 visits
<=90% of Token. Otherwise no promotion and no rerunning budgets.
If fit fails, separate missing explanatory features from capacity
before pursuing. If held contrast improves but ranking does not, stop
this imitation objective. None of this is independent replication.
