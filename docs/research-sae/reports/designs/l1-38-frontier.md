# L1.38: train on per-query competitive frontiers

Same old FIT endpoints, sparse slot budget, probe assignment and
document-level constraints as L1.36. Change only the supervision
and corresponding matched controls. No new evaluation panels.
Use the other folds' dual documents as independent background for
each block (a fixed uniform sample of at most 1024, no held document).
Within a probe row each model gets its own tenth highest background
score b. Set a = max(b - twentieth highest, 0.01 SD, 1e-8).
For one document let p=logistic((s-b)/a). Use soft teacher p as
target, student p as prediction. Student a times cross-entropy gives
negative score gradient p_teacher - p_student. The pullback to the
active document slots uses only training probes, never a held query.
This is a local approximation to entry into a competitive pool, not
an exact rank gradient.

Compare broad median cut (offset to 75th percentile of descending
index), teacher probabilities permuted across probes, inverse and
random priorities. Evaluate the exact FP16 score by strict dual
human wins and signed orientation. Also measure over held queries
the WeMM top-ten overlap and correlation on all held endpoints,
and teacher agreement on both margins. Use the L1.36 expansion
gate. Only expand if full dual transfer is positive, not merely if
the model mimics the teacher more closely.
