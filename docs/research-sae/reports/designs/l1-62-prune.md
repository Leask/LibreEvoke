# L1.62: predict the ranking damage of query posting removal

L1.61 saw a large reduction in estimated posting visits but little
evidence for phrase replacement. Isolate the query side. No document
change, dictionary growth, reranking, teacher calls or new labels.
Historical FIT, held block 1 then five blocks. Rebuild L1.50 scores
on training and held keys using each fold's training coefficients.

For each training query choose its weakest 16 of 64 slots, tie by ID.
Delete one at a time. For ordinary human comparisons and individual
dual sides compute the change in strict correctness, not agreement
with an arbitrary teacher. Average within task for each query and
combine equally, missing task contributes zero. This additive target
is not the joint counterfactual and simultaneous actions may interact.
Regress the query-centered changes onto weight, within-query rank,
opposing training DF, training conditional weight mean, dispersion
and quadratic terms using centered training standardization and
ridge .1 per sample. Add atom ID residual means shrunk by 20 examples.
Use equal training-query weight. No training family may cross blocks.

Delete three weak slots per query. Enumerate all triples. Require
estimated scan saving at least 90% of maximum from training DF on
every query. Maximize summed predicted utility, tie by higher DF,
then stable triple. Controls: highest DF, a uniform feasible triple,
shuffled targets within training query, omitting atom residuals, and
the signed reverse. Also report training-only target counts and a
post-hoc single-action-label oracle selecting by summed utility,
never as a student. Evaluate the held slate from actual Q61 codes.

Require at least 90% of the high-DF control's realized visit savings,
positive pooled and component wins and net over L1.50 and frozen,
nonnegative ordinary retention, no linked decline, and gains relative
to the feasible random and shuffled controls. No promotion without
new panels and independent replication. If the oracle works and the
student fails, separate weak supervision support from slot identity
transfer instead of tuning the cost threshold.
