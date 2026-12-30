# L1.50: separate absolute calibration from relative posting weight

Same L1.49 inputs, folds, semantic scores, lexical posting IDs, field
encoding, document-local permutation, evaluation and ordinary pair
weighting. Replace fixed temperature by learning a positive coefficient
on the semantic margin along with the ten role coefficients.

Divide all training margins by the weighted RMS frozen margin (one
constant per fit). Minimize weighted logistic loss on the linear
margin g*s + X*b plus 0.001 mean((b-g)^2) with 0.02 <= g <= 4 and
0.25g <= b <= 4g. This is convex. Replay with the same semantic scale
as frozen and b/g as the posting multipliers. Global positive rescaling
of all inputs must not change these ratios. No new validation panel.

Compare learned to frozen, common multiplier, shuffled roles,
joint (same additional dual side loss as L1.49), shape-only
(numeric vs rest) and replacing numeric with generic shape. Numeric
uses one vote plus two generic votes. Fit the two weights using the
same loss. Require improved ordinary over scalar and shuffle before
studying role contrasts further. To consider a student also require
positive dual pooled, macro and signed net changes, no ordinary
regression, and clear paired evidence before any independent holdout.
