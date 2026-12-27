# L1.20: extracting supervision from comparisons without a rank crossing

## Frozen before fitting

Use L1.19 FIT only (parent 0f56969f). No encoder, document, index, dose,
eligibility or serving changes. A1 chooses the ordered pair. A2 has to
have comparisons; the only permitted override is a sign reversal when
NONE of these comparisons changed strict win under the two signs. A2
silence is not a negative label. All other queries keep the L1.19 A1
action. T supplies labels for other training blocks only. Hold B product
families out of every view. Reuse the six non-B rotations and the five
linked-query blocks. Seal 12000..12007 and 12020..12027 together before
strict replay. Same FIT queries and judgments, not new independent data.

## Intervention, not a new judgment

For a comparison with original gap g, A1 shift d and legal mass m, set
t = m times the range of per-slot document differences. Then |d| <= t.
The exact reverse benefit is H = 1[g-d>0] - 1[g+d>0]. Keep H unchanged.
Only for H=0 and t>0 add C = F((g-d)/t) - F((g+d)/t), where
F(z) = 1/2 + z - z|z|/2 for z clipped to [-1,1]. This integrates a
triangular perturbation of the threshold over one transported span.
It is a compact-support proxy, not a calibrated probability or a larger
step. Scores, d and t rescaled together yield the same labels. C has
the sign of -d or is zero; the question is whether its weighting helps.

Use the signed sum over the absolute sum within each query-view, with
weight proportional to the absolute sum and capped at one unit per
query across all six rotations. An empty sum carries no weight. Fit
weighted centered ridge (0.10), train-only feature scaling and at least
ten distinct training queries. The primary adds C to H. Input is the
L1.19 feature vector plus A1/A2 continuous signed evidence, support and
agreement. At most 5% of A2-silent queries per held block and fold:
take positive estimates in descending order, tie by query position.
This is a ceiling, not a forced number of corrections.

Controls:

- hard labels without and with the new features; C alone; direct A2 C;
- replace the C weights within each query by absolute slope |d|/t on
  noncrossing comparisons while keeping total absolute C mass fixed;
- multiply C signs by one random sign per training linked cluster,
  preserving absolute mass, H, features and within-cluster dependence;
- repeat H and H+C only for dual T sides, weighted by the partner's
  actual A1 correctness (including inactive partners). No B partner
  enters fitting. These two arms diagnose direct supervision scarcity.
- Randomize primary reversals exactly within activation, mass and B
  exposure strata, then restrict to silent queries too. Use expected
  joint success without replacement per query. B exposure counts only,
  separately for ordinary and dual panels.

Report distinct contributing queries, noncancelled weight, sign
cancellation, linked-cluster effective count and the hardest held
block. Sum signed weights within linked cluster before computing
(sum abs)^2 / sum squares. Do not interpret ESS as independent labels.
Measure out-of-pool directional validity of A2 evidence on silent
queries (ordinary sign-sensitive cases and dual pivots separately).
Separate how much evidence is present from how often it is correct.

## Stopping rule

Use all 14,987 dual questions in each repetition; both sides must
strictly win. Ordinary excludes every dual product pair in either
order and measures the fixed eligible sign-sensitive denominator.
Aggregate within query component first, then bootstrap components and
separately equally weighted linked groups, 4,000 paired draws each.
This is exploratory; do not pool repeated observations as independent.
For both batches require ordinary lower endpoints above -0.50 pp and
pooled delta at least -0.50 pp versus original A1. Require positive
dual lower endpoints, pooled and leave-largest-out gains versus A1,
hard with identical features, slope-only weighting, cluster sign
control and both exposure nulls. Require at least six of eight dual
component wins versus A1 per batch. No substitution of an exploratory
arm. Passing would justify a new-data test, not encoder promotion.
