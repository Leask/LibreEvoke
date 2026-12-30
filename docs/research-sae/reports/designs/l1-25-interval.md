# L1.25: scale-free joint success intervals

L1.24's smooth loss preferred shrinking identical rankings. On the
same historical FIT only, estimate for each training example the
interval of u in [0,1] over which both sides win strictly, along
one score line s0 + u*(s1-s0). Average training success over a
uniform radius .05 around each center clipped to [0,1]. Evaluate
centers every .01 plus exact no-op. Select by .75 dual, .25 ordinary
component macro subject to ordinary loss <= .25pp on training.
Keep no-op on a tie, then prefer less intervention. Do not label
training intervals as development wins.

Primary intervention: flatten existing D384 activations toward their
own within-document mean. Test the analogous query-only change
separately. No atom birth or death. Quantize the interpolated code
back to FP16 for evaluation. Compare with random redistribution toward
a seeded permutation of the same weights (identical coefficient
search, not necessarily equal realized mass), and with frozen,
same BM25 plus semantic at 0-4x lexical coefficient, and a line
from frozen to binary lexical coverage at fixed alpha. Same folds,
one coefficient per model, same objective and budget. Lexical scale
line uses BM25 multipliers 0 to 4 with 1 as the exact default.

Block 1 smoke then five folds, linked product exclusion as before.
Measure component and cluster paired bootstrap, outside the largest
cluster, pooled, ordinary and correction damage. Require both dual
lower bounds positive against frozen, outside and pooled positive,
ordinary >= -0.50pp in both lower bounds and pooled. Require gains
over matched cheap and randomized alternatives before escalating.
Do not open new confirmation or old evaluation panels.
