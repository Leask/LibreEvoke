# L1.247: is the unstable part the interaction or the ranking response?

Use L1.246 TRAIN only. No new splits, hyperparameter search or labels.
Freeze the joint target and all list scores / codes. For each source
refit from its archived 63-probe rows. Verify the original coefficients;
then compare (a) dropping the three interactions from the original fit
without changing the main terms, (b) refitting the first four terms
by the original unit-ridge objective, and (c) the interaction increment
defined as full minus (b). Distinguish a deletion from a refit.

On the other market's archived probe design and responses, report the
unregularized relative squared-error reduction from zero: for parameter
b and sums G, r, c of the query-mean Gram, RHS and squared response,
(2 b'r - b'Gb)/c. This measures actual transfer of predicted local
effects before maximizing them, not ranking quality. For the increment
report the change full minus refit, not its standalone score. Resample
whole destination queries 2,000 times, model fixed, for paired lower
and upper 5% tails. Separately compute prediction cosine of the ES and
JP main and residual models in the equally mixed two-market design.
Do not use either diagnostic to fit or choose a model.

Measure held-market list ranking and old TRAIN W, P and private outcomes
with the actual same-cost allocator for (a), (b), full, and the opposite
of (b), plus equal-sign expectation and the old controls. Match all
original full rows and metrics. Isolate adverse interaction only if
full minus refit probe reduction has a negative upper tail and removing
it improves both held ranking metrics in both directions. Require the
same L1.246 gates including full and deletion for any additive promotion.
A fitted gain on probes but not on deployed actions calls for examining
the discrepancy between explored and maximized actions; otherwise locate
loss of transferable prediction before changing the policy further.

Run 32 source and destination rows per market first using the previous
origin order. Then repeat and bind the full run and its offline trace.
Do not reopen any confirmation, replication or US FIT panel.
