# L1.82: a signed second-moment test, not more step-size tuning

The first-order signal at the student output can be large even when
a single linear direction in contextual token features captures little.
Try a training-derived basis of quadratic features. Keep Q64/D384,
the frozen encoder, the existing posting support, the calibrated lexical
component, the L1.80 pairs, gain, loss and update count. No serving-time
teacher. Historical FIT only. Block 1 before all original folds.

Compute the negative derivative e for each token before centering,
at the unmodified score and unit gain using the L1.80 student training
scale. Set weights w = |e| / sum |e|. Use weighted mean m of token
features x. Form K = sum e (x-m)(x-m)' / sum |e|. For any unit direction
a the initial linearized improvement from a squared projection is
proportional to a'Ka. The largest absolute eigenvalue maximizes
its magnitude; subsequent modes repeat under orthogonality. This
criterion is before standardization and does not guarantee test gain.
Keep the first 16 modes by absolute eigenvalue, standardize each squared
projection under w and append it to the original 768 input channels.

Compare independent fresh 64-step heads with the same number of
trainable coefficients: mixture labels with these features (primary),
the same directions unsquared, directions from a coordinate permutation
of K squared, matched human targets with their own K and shuffled
targets with their own K. No held score or token enters a fitted
moment or scale. Replay the unaugmented teacher student and report
the extra basis storage separately. First verify direct derivatives,
eigenmode reconstruction, held exclusion, and original wins.

For identification also report relative reduction of Bernoulli KL
from L1.81's training-calibrated lexical baseline on train and held.
Reduce KL vs unaugmented and both feature controls on held data
in at least four folds for a transferable representation signal.
For a ranking candidate require component and pooled reversal wins
and directional net above matched human, shuffled, linear, permuted,
unaugmented, frozen and L1.50. Retain L1.50 linked reversal wins and
both pooled and component ordinary and agreement performance. Do not
promote diagnostic arms or infer ranking quality from KL.
