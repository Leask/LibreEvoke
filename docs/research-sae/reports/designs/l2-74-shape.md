# L2.74: can shape transfer without sacrificing human preferences?

[Series](l2-series.md) · [Teacher](../l2-70-teachers.zh.md) ·
[Prior failure](../l2-73-depth.zh.md) · [Previous inputs](l2-73-depth.md)

## Falsifiable intervention

The previous 79% variance term was not evidence of better ordering.
[What Score Distillation Transfers, v3](https://arxiv.org/html/2607.11465v3)
identifies a scale problem on teacher-mined candidates. Our opponents
come from a sparse Hybrid, not the teacher, and our human labels are
strict binary comparisons. [DIST](https://arxiv.org/abs/2205.10536v3)
motivates correlation, not any outcome in retrieval. Test a loss change
without changing the features. No Hindi, no Bengali readout, no new data.
This is the last trial on this 11-feature, fixed-support head if it fails.

## Separation

Only the L2.73 Bengali FIT 531 rows. Join connected components over exact
normalized question and the union of L2.65 aliases (page ID, normalized
nonempty title or normalized nonempty body of any retained judgment).
Greedily balance five bins by decreasing component size, ties by earliest
panel row and then lowest bin ID. Abort if <30 groups, any bin <32
questions, a training bank with <32 opponents or any alias violation.
Use each query exactly once for scoring and never for fitting its own
coefficients. This cross-fit is not fresh confirmation: selection of the
teacher and research question involved the exposed sample. Role-independent
document codes and the existing global lexical scale are fixed.

Within each training fold use only that fold's questions, retained
judgments and the union of their document IDs. Recompute the original
minimum-length wrong assignment within the fold with article and query
exclusions. Rebuild top 32 Hybrid opponents after excluding the query's
own retained judgments. Ties by original bank index. Do not train on
the other fold's teacher vectors, judgments or opponent identities.
All retained human comparisons used. Test the full 297,265 passages;
for descriptive out-of-fold teacher agreement alone reuse the 32
original L2.73 bank opponents (same across arms).

## Loss and constraints

Hold L2.73's features, calibration, question-equally-weighted human
logistic loss H, 1/2 squared coefficient penalty and L2 radius fixed.
The document code, semantic total and every posting stay unchanged.
On each unjudged list let s be the student scores, t teacher cosines, z
subtract the row mean and divide by population SD. Use mean auxiliary
loss 1 - mean(z(s) z(t)). The derivative with respect to the centered
scores is (rho z(s) - z(t)) / (32 SD(s)); it annihilates constant and
positive scale directions. Abort on zero variance. This objective is
not convex. Fit with analytic derivatives using SLSQP from zero,
ftol 1e-12, at most 500 iterations, same solver across arms. Verify
convergence, actual constraint feasibility within 1e-9 and stationarity
residual <1e-4 using nonnegative multipliers on constraints within 1e-7
of active. No restarts, line-search selection on held rows, or sweeps.

- **Shape**, sole candidate: H + correlation loss + ridge, with
  H(beta) <= H(0) on that fold. This compares the actual finite change.
- **Center**: replace only the auxiliary term by L2.73 centered MSE.
- **Wrong**: replace the teacher in Shape by the training-only mismatch.
- **Human**: remove the auxiliary, keep the guard.
- **Free**: Shape without the human constraint. Diagnostic; not a rival
  selected after seeing outputs.
- Frozen Hybrid, Semantic, Lexical. No fitting at evaluation.

Freeze all fold coefficients before full retrieval. Validate compiled
query against the linear form for each held query and every background
and judged row; full-sort check first 32 on each arm. Compare strict
human accuracy, nDCG@10, R@100 and coverage per L2.71. Record per-query
DF-work against unchanged Hybrid and full-corpus support. Report
teacher order concordance among 496 pairs per question, half for ties.
Do not use it in place of retrieval.

## Decision

Use 4,096 paired component resamples (seed 27401) with question means,
fixed folds and coefficients. Intervals do not include refit variability.
Require nDCG@10 gain >=.005 vs Hybrid and Semantic, >=.002 vs Human,
Wrong and Center, with lower 95% bound >0 on all five. R@100 lower
bounds >=-.002 on those contrasts, identical per-query DF-work vs
Hybrid, and positive lower bounds on teacher order gains against
Hybrid and Wrong. No post-hoc control promotion. Only a pass licenses
planning a new transfer population. Failure redirects away from
post-hoc scalar features to learning the actual representation, not
another adjustment to these weights, data, folds or penalties.
