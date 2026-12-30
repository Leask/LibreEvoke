# L1.255: independent-bank coactivation beyond the old span

Use L1.254 matched document rows, without labels or bank queries.
Reuse the L1.245 frozen ES and JP TRAIN queries only. Pilot 32 per
locale then 2,048 each. No panel reads, students or target grades.
The two banks share corpus provenance: this measures reproducibility
of a statistic, not generalization of ranking.

Restrict document codes to each Q64 support, include implicit zeros,
center across documents and compute the population covariance.
For each source bank independently recompute the old L1.249 features
using only that bank's marginal statistics. Remove their rank-ten
column span and the constant direction. Within the remainder take
the ten eigenvectors with greatest absolute eigenvalues of the
off-diagonal covariance. Use an equal-rank projected diagonal-only
selector and projected random permutation of the off-diagonal
selector (seed 125501, query row, bank). Record the old span as a
separate non-residual reference. Check rank, orthogonality, the
cutoff eigengap and isolated query pilot replay.

For every rank-ten basis U selected using A alone, take the inner
product of U' off(A) U and U' off(B) U divided by the full Frobenius
norms of off(A), off(B). If either norm vanishes, score all zero.
This signed replication score measures orientation as well as scale;
even a diagonal selector gets to retain all interactions inside its
chosen span. Repeat B to A. Compare the projectors across banks using
normalized trace overlap. Preserve both directions and markets.

Require in every bank direction and market positive replication
and positive paired gains vs diagonal, permuted and old spans, using
the fifth percentile of 2,000 fixed query resamples, seed 125502.
Require cross-bank projector overlap above the permuted reference.
If positive, test the same frozen subspaces with actual other-family
ranking. No claim about student availability or inference cost:
a production encoder cannot scan a reference bank per query.
