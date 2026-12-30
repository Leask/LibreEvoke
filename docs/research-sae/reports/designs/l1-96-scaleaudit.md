# L1.96: Does the item-specific lexical scale add anything?

L1.95 primary failed. The secondary prior head increased W and P.
Keep its coefficients fixed, no learning and no claim of a new head.
Replay block 1 then all FIT blocks, verifying full strict win and loss
counts for every panel. Freeze semantic contributions and float32
role-weighted lexical impacts. The prior applies 1 + s(d) to all title
words. Separate s into its mean across training items and its residual.
Compute actual float32 impacts after each intervention.

Account for nonlinear threshold crossings by averaging marginal
contributions in the two orders (mean first, residual first).
Check additivity for joint wins and joint wins minus joint losses.
Report raw and component, including outside block zero. Compare with
32 fixed random reassignments across held items per fold, and another
32 conditioning on exact title lexical posting count (not character
count). Retain singletons. Preserve the full item-scale distribution;
do not claim identical score movement. Seeds are sensitivity checks,
not independent samples. Do not use these controls for training.

Only pursue a document-conditioned student if the real assignment
beats the constant and both permutation averages on all W and P
summaries, full and outside, preserving ordinary and same-winner
against L1.50. Otherwise retire this title-only calibration route.
No additional labels, inference changes or model selection.
