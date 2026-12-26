# L1.14 diagnostic addendum: remove the coverage filter

Exploratory, after [the main design](l1-14-share.md) and coverage audit.
The primary gate failed against strength. Do not revise it or open
another split. Equal-weight component results were sensitive to which
groups happened to have a covered reversal. Audit overlap using the
frozen rows, both by identical group and by identical reversal.

Score all 14,987 FIT reversals once per repetition. Four fixed query
component permutations 11440..11443; five folds each. Exclude both
held-out queries and ALL product families appearing in that fold's
evaluation reversals from supervision. Train on all remaining within-
and between-pool comparisons with no A/B coverage filter. This changes
the training target AND the sample, not a causal test of either alone.

Repeat the original G policy, direct regression, K/T/I controls under
the same schedule. Fix G signs and budgets while swapping in strength,
other learned shares, or reassigning the same G share histogram in
descending original strength order (average exact strength ties).
Also swap just the sign model while retaining G shares and budgets.
Compare retaining G signs with original strength and constant budget
(mean over training queries). Report all four repetitions, equal
component and pooled effects, rescues and damage. No inference using
teacher information; no ensemble, threshold or checkpoint selection.
