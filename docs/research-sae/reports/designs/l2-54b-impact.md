# L2.54b-d: minimum-change ranking supervision, pre-score lock

[Sample](l2-54a-disjoint.md) · [Failure analysis](../l2-53-cross.zh.md) · [Series](l2-series.md)

Hypothesis: teaching known positives to keep winning by ever larger gaps
can destroy useful impact ratios. Change the *output target*, not a loss
weight. Use the minimum-effort idea of [Zheng et al.](https://faculty.cc.gatech.edu/~zha/papers/allerton.pdf)
and the motivation for a margin from [Acharyya & Ghosh](https://proceedings.mlr.press/r12/acharyya14a.html).
This is a single frozen partial-order correction, not their iterative
algorithms. No paper is evidence that this specific training will work.

## b. Frozen anchor

Work only on u5401. Use every known positive ID per question; no added
labels. All other documents are *unjudged*, treated as competitive
background, not verified negatives. For each fold use L2.52b calibration
(.1 times ratio of training-fold top ten semantic and lexical RMS),
applied to the original Q64 and D192. For each row keep top 16 background
IDs, lower ID breaking ties, plus known positives; freeze the slate for
all methods and epochs. This intentionally trades away dynamic discovery
to make labels and opponents identical. Keep the original temperature
tau = max(std(top 16 scores), .01 max score, 1e-6), before excluding
positives. Use raw dot plus scaled lexical score, as before. No labels
enter calibration. Verify sparse CPU with direct selected dot products.
Only the fitting folds supply slates and targets to a learner. Do not
report or use any rankings or outcome comparisons before all heads freeze.

## c. Repair training

Let z be each frozen slate's hybrid logits in units of tau. If every
positive is strictly above every background, y = z. Otherwise project z
onto y_pos >= y_bg + .1 for each pair by minimizing squared logit
displacement. For a common ceiling t, y_bg = min(z_bg,t) and
y_pos = max(z_pos,t+.1). The derivative vanishes when sum(y-z)=0;
find t by bisection. A tie also requires repair. This promotes weak
positives, clips only high background scores and preserves already large
margins unless an endpoint participates in another constraint.
Unlike L2.50, this is a relevance correction, not fitting compressed
scores to the original. A score target need not be realizable by a
single encoder. The ordinary examples with no initial inversion are
training examples with zero target shift, not removed examples.

- Repair: regress the new minus frozen hybrid score in tau units on
  y-z by mean squared error over real slate entries, then mean by query.
- Sham: same positive correction, same number, sum and norm of background
  corrections; permute the latter once within question with a fixed
  query-specific seed. Compare placement, not merely regularization.
- Compete: mean log-softmax of each positive against the 16 background
  entries, equal weights. Same slates, temperatures and data. Distinct
  objective scale, not an equal-gradient comparison.

Keep only the original 64 keys or fewer in all arms. Same L2.52 ViewHead
token features and topology, differentiable doubled/halved native
impacts with original semantic mass restored on the fixed support.
No straight-through estimate. Same per-fold initial parameters for
each arm, AdamW .003, decay .01, clip norm 1, batch 32, four passes,
seed 25401, identical batches. Train all five folds. Check the score
matrices on CPU and student initial predictions, no held gradient.
Freeze 15 heads and exact held outputs before evaluation. Keep an epoch
trace of training loss and fitted error on **training** targets.

## d. Full-corpus readout

Rebuild predictions from weights, recheck stored predictions, support
identity, cost per row, calibration and slate scores. One query alone,
no candidate lookups at inference. Evaluate the 233,009 documents in
CPU sparse FP64. Report nDCG@10 and R@100 as equal mean of three
source averages (one question per component); stratified paired
bootstrap, 4,096 replicates, seed 25401. Include pure semantic,
BM25, frozen Hybrid and every learned arm. Report per-source results,
mean/p95 DF-work, counts and aggregate loss/gain on initially
strictly separated vs other rows, plus displacement of query mass.
These are mechanism diagnostics, not independent confirmation.

Replicate only if Repair improves nDCG@10 by >= .005 over **each**
of Hybrid and Semantic and >= .002 over both Compete and Sham, with
all paired lower bounds > 0. Require R@100 lower >= −.002 against both
frozen semantic and hybrid, no source nDCG loss over .005 vs Hybrid,
and identical work vs Hybrid. No seed, temperature, margin, cohort,
slate or epoch retry on failure. If Repair only limits damage, do not
declare success. If the model fits little of the target correction,
distinguish constraints imposed by fixed features from failure to
generalize; do not treat these exposed questions as validation.
