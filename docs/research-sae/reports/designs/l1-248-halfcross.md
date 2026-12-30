# L1.248: separate intervention repeatability from family transfer

Use only L1.245 ES / JP TRAIN lists in their original order. Pilot 32,
then all 2,048 per site after an exact pilot replay. Freeze Q64, document
codes, item order and disjoint alternating family halves. No US scoring,
L1.22 data, new split search, release changes or online reranker.

On each half fit a privileged direction using 63 feasible L1.246 paired
probes with index r. Regress the arithmetic mean difference in strict
pair accuracy and nDCG@10 (plus minus minus) on the actual change divided
by one-sided mass, ridge penalty one on the sum loss, no intercept.
Zero numerical differences <= 1e-12. Measure uncentered predicted vs
observed cosine with probes r + 1,000,000 on the same half and opposite
half. Save all three inputs to each cosine. This is diagnostic only.

Move the same Q64 budget with each direction or its negative. Compare
to untouched, raw strength, raw reflection and an entire refit on
permuted source grades (seed 124801, row and half). Fall back to raw for
a null direction in either fit. Never drop a query: undefined metrics
are -1 for all arms and count as zero difference. Average both directions
within query. Save per-arm utilities on the original and opposite half.

Advance to student design only if both sites have positive opposite-half
cosine, strictly positive opposite-half pair and head differences vs
every control, and positive 5th percentile of 2,000 query-bootstrap
mean composite differences vs each control (seed 124802).
No selection by activity or pooling across markets. Even passing this
screen would not qualify a model: the direction sees graded products.
