# L1.239: learn a position, not a direction

L1.238 supplies a sign-invariant target on TRAIN only. Use the
mean of both normalized private U profiles per source query.
No shared labels as supervision. Train on ES for JP and vice versa;
no target inputs to fitting. Each deployment-style input is only
one Q64 and the frozen SlideOn head. No document, bank lookup,
target history or roster position. Reference outputs used only
after predictions. This tests transfer of one location, not retrieval.

Recompute legal locations from raw movement. Use within-query
midranks in [-1/2,1/2] over legal choices. Center the target over
the same choices. Weight each query equally, then solve squared
error with a unit ridge penalty on the sum over queries. No tuning.
Use deterministic atom ID tie breaks; select exactly one legal slot.

Nested models:
* Strength: Q64 weight, capacity and count of fitting increments.
* Static: add encoder column norm, effective bias after centering,
  output gate and reconstructed activation before gate (approximate).
* Geometry: add average, maximum, activation-weighted and RMS cosine
  to other Q64 atoms, plus regularized novelty, the reciprocal diagonal
  of the inverse of I + normalized Gram. No raw atom IDs as features.
* Scrambled: preserve static and replace unit vectors by a single
  fixed atom permutation for both fitting and evaluation.
* Displaced: keep feature matrix and assignment cost; rotate private
  utility by half the choices within each query in atom ID order.
Also report the largest legal original weight as an untrained rule.

Primary measurement: selected shared U minus matched capacity mean
(L1.238). Also report raw U, adjusted U on shared mistakes, number
of strict mistakes that could now flip and correct sides put at risk
under oracle inner reassignment. The latter are not achieved outcomes.
Check full-source fitting with 32 destination episodes per site before
expanding and exact prefix agreement. Save both source parameters and
independently encoded destination features and selections.

A geometry recommendation requires beating static, scrambled and
displaced. The separate static recommendation must beat strength
and the untrained rule. Each requires a strictly positive 5th
percentile against zero and the named controls in 2,000 paired
episode bootstrap draws per site, positive adjusted mean on mistakes
and strictly higher unadjusted U than the named controls in both
markets. These descriptive screens do not authorize a model change.
If neither passes, inspect whether a simpler rule is already explaining
the shared gain and test reference-free effects before retraining.
