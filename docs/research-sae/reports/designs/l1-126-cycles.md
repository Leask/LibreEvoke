# L1.126: learn the correction on real preference cycles

Historical US FIT development only. Do not generate a preference for any
unjudged product. Do not rank two queries against one another. Test a
new source of *identification*, not another grid width or loss weight.

Each training comparison gives two observed query-product edges. Keep
one row per distinct edge for the geometric operation, independently
of the number of sampled wins. For X the nine soft-cell contributions
on these edges, minimize ||X - A(query) - B(product)||_F^2. The residual
R has zero sums on every query and product; the orthogonal complement
is the additive part. On a connected tree R is zero. A common product
between two queries is not sufficient; a closed alternating path is.
Record edges - queries - products + components and energy, and test
with a six-edge cycle that cannot be expressed as an observed rectangle.
This is not L1.84 conditional teacher distillation. No teacher scores.

Keep the old score b = lexical + frozen SAE as the full anchor. During
training replace the nine-dimensional response to a multiplier change
by R. The objective sees b + R(c-1), not Rb. All observations still
enter the original component-weighted logistic fit with the same nine
coefficients, nuisance gain, bounds and penalty. Control A uses X-R.
Control B keeps exposure graph and degrees exactly but randomly
permutes product identities within query (seed 112601 + outer fold)
only while projecting training responses. L1.124 uses X directly.
The projection is Euclidean on distinct edges, not orthogonal in the
pair-weighted loss. Some comparisons yield no signal except to the
nuisance scale. Do not interpret the number of cycles as independent n.

Inference always applies the coefficients directly to the soft basis
and then uses the original L1.68 response with L1.124 fractional slack.
No projection, product intercept, other slate or second query is available
at serving. Measure the squared discrepancy between projected and actual
pre-context training shifts relative to the actual squared shift over
ordinary pairs. This is not a held-out performance measure.
Only use training keys to build or project. Check disjointness and
replay earlier FP16 controls on held products.

Smoke fold one then five. Primary cycle must beat lexical, hard grid,
hard slack, soft slack and both controls on W and P (totals, component
and linked means) and keep ordinary and agreement vs lexical, both
full and outside fold zero. If the cycle objective fails and squared
discrepancy exceeds actual training shift in at least three folds,
do not tune the projection. Test whether a representation can produce
a correction with genuine interaction at inference before training
another ranking head. No confirmation or replication panel access.
