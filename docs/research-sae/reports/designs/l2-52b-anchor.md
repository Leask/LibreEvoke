# L2.52b: score calibration and competition contract

[Pair cohort](l2-52a-views.md) · [Dynamic opponents](l2-46-refresh.md)

Before scoring the cohort, freeze full 233,009-document Q64/D192,
BM25-only, and hybrid controls. Per fold, alpha equals .1 times the ratio
of RMS top-10 scores for semantic and lexical paths (separate top lists
including zeros) over only the other four training folds' paired questions.
No label fitting, ordinary or held question influences this fold's alpha.
Both control and learner use the same fold calibration. FP64 full scoring;
expected tie credit for known IDs, never pad with misses. Report absolute
scores for all 853 pairs and the 768 ordinary rows separately by source.
Only descriptive exposure, no hyperparameter decisions on these outcomes.

For training store a question-specific temperature, the population SD of
the frozen hybrid top 16 *before positive removal*, floored at 1% of
that row's maximum score and 1e-6. Recompute for each calibration. Report
visit counts (nonzero lists including the full lexical path) and timing
of deterministic FP64 ranking. Preserve original ids and ordering. Test
a full forward on 32, 256 and all rows, with independent direct dot checks
on a fixed prefix and check the two control branches. No trained results
until the optimization and advancement contract is locked. No readout,
new labels, replacement sampling or change in budget from the cohort.
