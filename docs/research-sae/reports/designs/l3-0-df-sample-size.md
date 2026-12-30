# Why did the thread-matched DF control overshoot?

Follow-up after observing [price3001](../l3-0-df-sample.json). Not independent
confirmation; no additional draws, model changes, grading, score or tuning.
Use the [same exact input restrictions](l3-0-df-sample.md), parent pins and
limits. No changes to the original decisions. One analytic readout then
stop. T was a comparison matching selected multiplicities, not a uniform
document sample. Correlation alone changes variance, not the expectation
of a linear tally with equal document inclusion probabilities.

Hypothesis: even averaging infinitely many T samples gives a positive
mean work error. Check the sign against zero before attributing it to
the sampling law. Let k be the next descending draw size, b requests of
that size, h threads with at least k documents, a threads already taken.
All a qualify. For every as-yet unused eligible thread the conditional
inclusion probability in this block is b/(h-a). Multiply by its survival
so far and k divided by its actual size for the marginal per-document
contribution. Sum across blocks. Verify against enumeration and that the
probabilities sum to the exact number sampled. Use these probabilities
to compute the expected estimated per-query work and its mean two ways.
p95 of expected visits is **not** expected p95. No power statement.

Separately, for J and J-out use the exact fractions of documents chosen
within each corpus thread-size stratum as equal within-stratum weights.
Subtract the census from that standardized estimate to measure the part
associated with the size mix. Subtract it from the observed estimate to
obtain the remaining within-size difference. Both parts must add back to
the published mean errors. This is an accounting identity, **not** the
propensity of human selection. Do not interpret the residual as a causal
effect of relevance. Do not turn any of these calculations into an
acceptance rule or replace the corpus refresh with a new tuned estimator.
