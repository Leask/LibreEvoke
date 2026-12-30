# L1.159: own and linked training influence

Mechanism test on historical FIT, not a new generalization estimate.
Rebuild L1.155 gradients and L1.156 stored coefficients per training
complement and verify the normal equation, the L1.157 single-swap
decision on both train and held and L1.158 archived choices.
Use only training labels in attribution. Do not retrain upstream.

For centered X, A = X_train^T X_train + lambda I and training
token gradients Z (zeros on held), raw fitted token shift is

    Y = X A^-1 X_train^T Z_train.

For each token, split the right-hand sum into columns associated
with that same query, the rest of that linked group, and all other
linked groups. Keep the inverse, intercept, gradient scale and step
normalizer fixed. Compute per-part dot product with Z relative to
the original total and pre-clipping energy relative to Y. Cross terms
prevent adding energies. Only the dot products add.

Compare full output, own only, removing own, removing whole link,
and removing whole link with a single positive rescaling to restore
original training RMS before clipping. Apply the original radial cap,
FP16 path and L1.157 single exchange using original strengths. Measure
each training complement separately; never pool their outcomes.
Deletions exclude a gradient source, not all possible leakage:
feature covariance, lexical and document scores, scalar normalizers
and the other intent in a label are frozen. These are not predictions
of newly fitted left-out groups.

Require positive out-of-link dot products and strict training W and P
gains at all weightings in every complement for both out-of-link
policies before further fitting this target. Otherwise investigate
supervision geometry rather than larger fits. Reproduce fold 1 first.
No new candidate evaluation on held, no access to independent panels.
