# L1.307: learn the signed value of a neighbor's neighborhood

After the L1.306 risk screen, stop pricing unsigned perturbations. Fit
signed human preference residuals from L1.301. Do not change source
calibration, labels, movement, four hybrid cells, or data. Aim to
supply a genuinely new feature, not another loss on seven columns.

For each query compute the L1.289 seven standardized columns X and the
cosine graph G of its 64 normalized projection vectors (zero self).
Send X over G once. Remove the span of the constant and X on that
query; standardize each non-degenerate remainder T. Thus a joint
ridge on [X,T] keeps the old X coefficients exactly in real arithmetic.
Keep the old regularizer .01; learn one shared seven-vector on T.
Matched sham: conjugate G by a cyclic shift of 32 in sorted atom ID
order before sending X. This preserves all eigenvalues and zero self.
No document, statistics of other serving queries or additional
forward pass are allowed in the query map.

Compare R+T, R (original residual), H (human), R+sham trained exactly
as T, raw, R-T and no change. All nonzero actions use the same L1.220
grid. R-T negates only the learned innovation. Use ordinary original
TRAIN lists and L1.211 reversal probes, training ES to JP and JP to
ES. Fit at 32 queries with 16 probe groups first, then 2048 with
all 404/314; replay pilot and require exact original R and H actions
at scale. Keep US FIT, L1.298 suffix and L1.22 shut.

Measure incremental teacher squared-error reduction divided by total
squared residual target, on active half lists at the destination,
only after fitting on the opposite market. This is diagnostic.
Primary gate per direction: 4096 paired query draws with positive
lower 95% percentile nDCG@10 differences against R, H, sham and
no change; greater nDCG than raw and subtraction; no lower ordinary
strict accuracy than R/H/sham/no change. Also require more dual
wins than R/H/sham/no change, more net wins than unchanged and no
fewer private correct comparisons than unchanged. No postselection
of sign, layers or coefficient. If even the signed teacher direction
does not transfer, check whether it is reproducible between the two
original product halves before increasing model capacity.
