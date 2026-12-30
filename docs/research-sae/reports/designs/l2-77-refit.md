# L2.77b: train against the index that will actually be searched

[Source rule](l2-77-budget.md) · [L2.75](l2-75-projection.md) ·
[Control from L2.75](l2-75-fit.md) · [L2.68](../l2-68-transfer.zh.md)

The prespecified refit condition passed: 961/961 positive judgments
retain positive scores; Token96 minus Hybrid96 is +.008832 with
positive lower bound but Token96 is far below Token192. Compare the
same number of updates at identical D96 query-time support. Test
changing the training distribution, not a larger model.

[Hybrid thresholding, section 3](https://sites.cs.ucsb.edu/~tyang/papers/2023SIGIR-HT.pdf)
discusses the gap from differentiable masks at training versus hard
index construction. Here *no document gradients are needed*: take the
exact post-quantization hard cut for both training and retrieval.
[Static pruning, cross-engine results](https://arxiv.org/html/2608.16309v1)
distinguishes document and posting-list pruning on other engines. Their
results with other models, k and in some cases two stages do not
predict one-pass mSlideOn+BM25 retention or latency here.

## One change, fixed intervention

All original five L2.75 Bengali FIT components/folds, token and atom
inputs, weights, controls, lexical scale, human pairs, solver, seed,
training-only guard, spectral radius and initial zero W. No data from
Hindi, no additional teacher calls. This remains selected source data,
not a new replication. Cut the 3,530 bank documents with L2.77a's D96
implementation. Rebuild the sparse scores, the 32 highest-scoring
other documents among each fold's training bank and the score RMS
normalizer from the *compressed* hybrid. Reuse the fold-restricted
query permutation. Report turnover vs the D192 training opponents.

Fix four readers per fold; no combinations, sweeps or replacement:
- Aware (only candidate): the L2.75 Token objective with true WeMM.
- Human: exactly the human-only objective.
- Wrong: the same WeMM using the incorrect query assignment.
- Restore: same human constraints and auxiliary row Pearson loss, but
  replace WeMM with the original frozen Hybrid192 scores evaluated on
  the *same* 32 D96 competitors. Never train on held questions or tune
  auxiliary targets on them. Nonconstant rows required.

Each linear score derivative uses the actual kept document columns.
Check bank identity against full-corpus D96, normalized targets, spectral
constraints, positive support, mass, per-question work and full score
prefixes. Reproduce the two D96 control table hashes from L2.77a.
Report all arms on all 531 questions, 297,265 passages as before.
Only deterministic FP64 single-threaded CPU computation in memory,
read-only on completed source files with a separate process lock,
per-fold matrix and score fingerprints plus aggregate receipt. No new
active result writer on Rio. The exploratory matrices are not release
artifacts. No concurrent touch of active GPU inputs or outputs.

## Interpretation

Same 4,096 paired component draws as L2.77a. Useful adaptation requires
Aware vs Token96 (post-hoc trim) >=.005 nDCG, vs Hybrid96 >=.005 and
vs each of Human, Wrong, Restore >=.002; require all paired 95% lower
bounds >0 and corresponding R@100 lower bounds >=-.002. Also require
retention vs Token192 (both lower bounds >=-.002) before any attempt
at independent compression validation. Report remaining loss even if
controls fail. Failure stops this fixed D96 query-only recipe; do not
tune its cutoff or projection capacity. Look at document-side retention
of discriminative effects, or storage without support removal, instead.
