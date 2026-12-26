# L1.13: agreement across independent competitor pools

FIT only, exploratory after L1.12. Freeze before scoring. Do not open CAL,
HOLD, ESCI test or WANDS outcomes. Reuse the verified title-only catalog,
Q64, D384, FP16 and alpha. No deployment or runtime changes.

## Split

Use the original FIT queries. Join identical normalized titles, and union
near duplicates with >=5 retained tokens per title and Jaccard >=0.80
after stripping numbers and supplied color words. This is a proxy, not
a true product-family field. Remove additional supervision matching the
non-FIT crossed pool. Randomly assign proxy families to three global pools,
seeds 11300..11315. Rotate each pool once as C. Keep C's original crossed
rectangles when both queries have at least one distinct, strictly judged
within-pool comparison in each of A and B, never require nonzero changes.
First four assignments were checked for counts only.

Primary: all admissible human comparisons for those FIT queries. No inferred
negatives; no document outside A or B in the respective teachers. Compute
each teacher once per pool, minimizing the L1.12 regularized shortfall using
individual feasibility instead of the two-sided check for the extra rows.
Additional titles get their own frozen postings; BM25 uses the pre-existing
vocabulary, mean length and IDF. C is always scored with original postings.
Secondary: original crossed teachers only with original joint feasibility.
Do not compare populations directly. Report broad teachers on the intersection.

## Decisions

A teacher outputs one bounded Q64 multiplier delta per query shared by
all its competitors. Compare two individual teachers (mean of outcomes),
their arithmetic mean, pooled training, and the following masks on the mean.

- Primary agreement: retain if both sides have the same strict sign and
  absolute change >=0.0005. Never use C for selection.
- Shrink the entire mean to the same per-query L2 norm.
- Retain the same count of largest absolute changes.
- Draw random positions in four strata defined by query impact and absolute
  mean change (median cuts). Match retained counts per stratum; assign
  the same magnitudes in rank order, keeping recipient signs. Use 16 draws
  per split. These are matched before rounding, not equal score changes.
- Keep only the complement of agreement as a diagnostic, not a candidate.

For each component pool repeated eligible rectangles and rotations before
averaging components equally. Pair all contrasts; bootstrap original
components 4000 times; do not treat rotations as independent. Report
component count, actual FP16 activity, fixes and losses. Check sensitivity
to components linked by shared supervision families. Also report split
variability. Intervals are exploratory, conditional on the sampled folds.

Require >=100 components with some non-identity FP16 agreement output,
>=0.005 absolute joint gain over no change and positive paired 95% lower
endpoints vs no change, simple average, single, shrink, top-count, pooled
and matched random. Require gains vs no change and mean in at least 12/16
assignments. Otherwise no student training on this target. A pass only
warrants a student pilot on held-out queries; it is not qualification.
