# L1.133: does a fixed off-graph reference improve actual ranking?

The only new inputs are the two L1.132 unlabeled document banks.
No query from either, no new preferences. Reuse five old FIT training
folds and identical scoring endpoints. Reproduce original L1.50,
hard grid, hard composite and L1.124 soft composite on every fold.

Hold L1.50 lexical, L1.68 contextual head and all ordinary training
preferences fixed per fold. Fit L1.124 soft cell multipliers separately
using each reference for both training and index construction. A and B
use the first 3840 documents (480 complete slates) in each fixed bank,
respectively. Use 3840 because 2 x 3840 fits in the smallest training
pool. I and J use equal disjoint random draws from the current training
documents without replacement by ID (seed 113301 plus fold). Check
absence of held document IDs. Match reference count, coefficients,
loss, support and rounding. Record actual slots, index movement,
training and held costs separately from any end-to-end latency claim.
This compares availability of outside data vs internal references;
coverage, family mix and training overlap are not identical.

No bank selection: require BOTH external fits to clear all historical
baselines and BOTH matched internal arms on reversal W and P at pooled,
component and linked resolutions, all and outside fold zero. Require
ordinary and agreement wins at least L1.50 everywhere for both. No
switching based on target outcomes. The two runs share development
labels and evaluation and cannot count as independent replication.

Separately measure W decision changes and per-side margin RMS between
A and B vs I and J on held scores (all and outside zero). Stability
requires fewer W changes and lower RMS for all three tasks in both
scopes; this single comparison is diagnostic only, not a substitute
for superiority. If unsuccessful do not choose the best source,
resample or sweep the bank size. Treat newly acquired supervision
as a separate, precommitted training intervention.
