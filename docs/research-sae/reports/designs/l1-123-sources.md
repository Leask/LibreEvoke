# L1.123: separate document references and human training source

Historical FIT only. Target i=1..4, never train on i. A is the remaining
nonzero blocks, B is block 0. Keep the historical outer L1.50 BM25
calibration fixed across all arms (it was trained using both sources).
This identifies conditional effects, not a fresh benchmark or a model
eligible for promotion. The observed agreement rows depend on historical
judgments. Only ordinary training comparisons may enter either learned head.

Cross three independent draws per source of 4,096 unique reference
documents with three draws per source of 24,576 distinct comparisons,
without replacement inside a draw. Reuse the same samples across factors.
A and B can differ in queries, products, components, links and reference
overlap. Record actual counts and selection hashes. Fixed training recipe:
component-balanced nine multipliers with nuisance scale; independently
a component-balanced 64-step contextual document head. Compose as L1.70,
unchanged FP16 posting support. No live teacher, routing or switch search.

Measure actual sparse ranks after quantization for every crossing. Report
the mean of metrics, never ranks of averaged test scores. Compute strict W
and P, ordinary and agreement, pooled and component and linked. For each
source factor hold the other draw fixed. Measure squared differences of
margins and changes of binary W between A and B fits minus the average
within A or B (distinct draws). This estimates squared separation of the
conditional mean response on fixed examples. Keep negative estimates,
not normalized by noisy within-draw effects. Repeat margin analysis on
the nine weights themselves. Also report source changes on direct grid
scores without context to isolate composition with the learned head.

Smoke target 1 first, then all. For each task call an axis dominant only
if its strict W disagreement excess is positive and greater than the
other in the pooled study and at least three targets. If supervision
dominates on reversals and agreement, test whether dependence on query
or component mix explains its excess; if reference dominates both,
test a source-stable representation. Otherwise separate the tasks and
measure the tradeoff, no per-target selection. Do not use independent
confirmation, replication, reserve or other held labels.
