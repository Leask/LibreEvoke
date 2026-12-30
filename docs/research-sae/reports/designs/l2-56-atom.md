# L2.56: can the same student learn feasible atom distributions?

[Feasibility](../l2-55-feasible.zh.md) · [Identity](../l1-12-atom.zh.md) · [Strength baseline](../l1-14-share.zh.md) · [Movement](../l1-16-joint.zh.md)

**Fit gate only.** No repetitions on held data. For the same 1,842
training questions of L2.54 fold zero, re-index the f5501 primal
solutions by key, verify starting weights and both endpoint MSEs, then
teach the same ViewHead the resulting probability distribution (divide
each impact by original total mass). Use KL(teacher || student) averaged
per query; no background scores in the training loss. This maps the
update into key space instead of sending the squared logit error back
through the transpose of the document matrix at every step. For fixed
base w and a learned log multiplier r, student probabilities are softmax
of log w + r; the gradient with respect to r is student minus teacher.
Zero entries are masked. Solved rows are native teacher targets.

Compare Atom with Shuffle: within each consecutive block of eight
original descending impact ranks, permute the positive keys' target/base
ratios without replacement, then restore total mass. Seed per TRAIN
ordinal [25601,ordinal]. Same ratios up to common scaling, same ratio
limit and zero shifts, not necessarily equal mass moved. Measure that
imbalance. This preserves coarse original strength effects but can
keep unchanged assignments and identical values. Use the same initialization,
training order, architecture, precision, optimizer and four passes as
p5402 fold zero, no extra epochs. Reproduce its frozen Repair endpoint
on **training** rows and use that as the score-space control.

Report final clean atom KL, fraction of original score-repair error
removed, effects on solved and conflict rows, mean TV movement, per
domain effects. Evaluate only fit diagnostics. Require Atom to reduce
score repair MSE by >= 5% of the untrained error, >= .03 more removed
than each of Shuffle and Repair, and improve true atom KL over both
controls. If not, do not evaluate a new cohort or tune the weights.
Distinguish shared-feature underfit from a target that rewards the
wrong coordinates. Positive training evidence buys a new experiment,
not a model claim.
