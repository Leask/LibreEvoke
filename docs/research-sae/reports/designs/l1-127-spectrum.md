# L1.127: observable interaction capacity, not ranking utility

Use only historical FIT ordinary comparison endpoints. Do not use
winner signs or change the sampling; ordinary eligibility already
depends on judgments. No training on held labels or new dataset access.

Freeze nine document-response columns as in L1.124. Compare nine query
columns with exactly the same document DF axis, but query relative
strength (query means from training queries only). In both cases the
columns sum to the same frozen semantic score. The response here is
the pre-context continuous grid, not the FP16 composite. No reranking.

From each graph remove query means to get X. Let R be the orthogonal
residual after fitting both query and product intercepts, as in L1.126.
Bound the fraction of within-query change attributable to interactions:
max over directions v of ||Rv||^2 / ||Xv||^2. Discard modes of the
denominator Gram below 1e-10 times its largest eigenvalue; state the
retained dimension. Fix max absolute coefficient to one. A half step
in either sign is feasible in the old box. Apply the training direction
unchanged to the outer graph. Separately compute the latter's maximum
as a diagnostic ceiling, never transfer its direction back. Audit the
L1.126 selected cycle direction for the document representation.

Repeat with the 2-core (iteratively peel degree-one vertices on either
side); a surviving bridge can still have zero residual. Verify the same
interaction Gram before and after peeling; removing leaves cannot change
a circulation. Recompute denominator, maximum and direction inside
training for each scope. Compute aggregate transferred fractions using
summed energies, not means of percentages or counts of cycles.

Advance a query-only training hypothesis only if it beats the matched
document direction in transferred fraction and raw squared interaction
on at least four of five targets and pooled in each scope. Also report
pooled outside block zero. A large maximum or high transferred fraction
alone is not evidence of better ranking. If only fraction improves, test
magnitude and alignment before any new task loss; otherwise do not
choose which side to train by this statistic. Small fold first.
