# L2.6c: remove both endpoints before deriving supervision

[L2.6b](../l2-6b-project.zh.md) found a feasible fit but no evidence of off-list transfer. The fit had seen the exact evaluated products. This diagnostic replaces neither full-list nDCG nor cross-family validation.

Take every strict human pair on the same 1,536 TRAIN FIT lists. Fit the **unchanged** dispersion-matched, clipped, rounded Q64 solution on each of:

- all titles in the list (replay z02);
- just the remaining titles, excluding both products being compared;
- the same remaining titles with the residual shuffled using independent default_rng(26003) permutations in row-major strict-pair order;
- only the better endpoint withheld, and only the worse endpoint withheld. Report the arithmetic average of the two resulting accuracies, not a chooser. Both are privileged.

No held score enters centering, scaling, regularization or projection. If fewer than two titles remain, keep the frozen query; report such pairs. Human grades define evaluation pairs only, never regression targets. Use the existing judged baseline and apply the relative FP16-weight adjustment in FP64. Check score/decision agreement with the first diagnostic for frozen and privileged references. Every pair has its own fitted query. Do **not** rank across these inconsistent score vectors. Macro-average strict-pair wins with half credit for ties, first within query, then uniformly over queries with strict pairs. Include relative changes, paired bootstrap and corrected/broken counts. This is conditional association on the same lists, not an independent estimate. Neither a positive result nor a negative result identifies family transfer. Teacher embeddings and student codes are already cached.

If leaving both out gains >= .003 vs frozen and >= .002 vs shuffled with both lower 95% bounds positive, proceed to a product-family exclusion design. Otherwise do not launch student training on this supervision, even if observing one endpoint brings the effect back. Avoid compensating by more of the same background, parameter tuning or testing alternative splits.
