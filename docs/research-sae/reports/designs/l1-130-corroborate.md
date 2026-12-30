# L1.130: can repeated activations help within fixed query support?

Only repeated ESCI US FIT. No new labels or split, no new families.
Freeze lexical L1.50 and the L1.124 soft document head. Reproduce the
L1.50, L1.66 hard grid, L1.70 hard composite and L1.124 soft composite
tables on every excluded fold. Use the historical settings including
the prior treatment of missing document peaks.

Train on component-balanced ordinary strict preferences only. For each
slot use L1.129 Z: membership times within-query weighted deviation in
each fractional cell. At inference multiply the original query mass by
1 + Z (c - 1), then FP16 once. As ||Z||_1 <= 1 and 0.5 <= c <= 1.5
support is conserved barring underflow, which must fail. No change
to lexical or document representation, query count or posting visits.
Measure rounded movement and mass drift, not wall-time claims.

Optimize all four heads with the same L1.66 regularized logistic loss,
nine ratios and nuisance scale. Primary: h = 1 - peak share. Controls:
the depth bound, broad matched rotation and depth-matched rotation.
The latter is a sensitivity control with limited coverage, never proof
of information conditional on count. Require strict W and P superiority
over all seven controls at pooled, component and linked resolutions,
both overall and outside fold 0. Preserve L1.50 ordinary and agreement
successes in each view. Smoke fold 1 then full. No online reranker.
