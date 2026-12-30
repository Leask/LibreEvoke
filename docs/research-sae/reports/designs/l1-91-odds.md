# L1.91: learn joint log odds from two independent text encoders

Replay exactly L1.89 support, labels, impact/component weighting and
five blocks. Historical small block 1 first. No rank changes. Instead
of two marginal fits, learn one BCE against the actual one-corner
frequency using the sum of two linear functions plus an intercept.
Same L1.89 features standardized on training mass, same ridge .001.
For a fixed atom, the predicted odds factor as positive query and
item terms; no opposite text is needed to form either term. This
is not a claim that probabilities are separable or appropriate as
amplitudes. Check the factorization numerically in logit space.

Compare the same fitting on base features, within-text shuffled extra
features, shared column permutation (same permutation on each side),
L1.89 side-specific column permutation, and each side alone. In addition
to L1.89 product, fit intercept and slope on the product logit and
separate slopes on its two marginal logits. These are training-fold
predictions for the training calibrators and untouched held predictions
for evaluation. No cross-fold prediction used to fit a calibrator.

Before changing amplitudes require lower historical held log loss AND
Brier, component and pooled, vs base, both column permutations, within-
text shuffle, both recalibrations and the unchanged product. Require
lower held log loss than the best single side in both summaries, and
lower component log loss than base in at least four blocks including 0.
Do not pick an alternate head by held performance. A pass only permits
a matched posting intervention; no acceptance or new validation.
