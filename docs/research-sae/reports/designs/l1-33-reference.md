# L1.33: can a document prior remove common errors?

Use historical FIT only. Test the sparse hybrid first, and in parallel
diagnose the L1.31 cached dense dual endpoints. No ordinary 9B scores
needed. Do not use other panels. No tunable parameters.

Following [CSLS equation 6](https://arxiv.org/pdf/1710.04087),
drop the query-only constant and divide by two. For each held document
subtract half the mean score of its ten nearest queries from the other
four folds. For the sparse arm substitute the unchanged hybrid score for
cosine. Pool all eligible training queries uniformly, not proportional
to judgments. Verify disjoint linked clusters and families. Use exact
query/document scores and no in-fold peers. Run block 1 then all five.

Compare to the same scorer uncorrected, all-reference mean instead of
top ten, reversed correction and within-fold shuffled priors. Verify
within every rectangle the sum of the two oriented margins is unchanged.
Count paired saves and harms and compare absolute common bias. Use the
L1.32 dual gates and the full ordinary screen for the sparse arm only.
This is an offline mechanism check: a document offset is an extra index
statistic; negative scores and pruning would need separate qualification.
Do not interpret dense reference changes as a sparse student.
