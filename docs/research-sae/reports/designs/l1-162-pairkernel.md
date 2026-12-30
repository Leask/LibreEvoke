# L1.162: cross-link orientation before an action

Historical FIT training complements only. Do not score a held policy.
Audit the opposing rectangles, order query IDs canonically (not by
which item won), and orient documents by the first query's preference.
Average unit directions of document differences within each unique
query pair. First normalize each D384 document. Keep zero directions
as zero. Baseline Q64 and documents are the same replay as L1.161.

Compare two kernels between query pairs (a,b) and (c,d), where k is
cosine on unmodified Q64. Normalize each kernel by its diagonal norms,
setting collapsed pairs to zero.

    contrast = k(a,c) - k(a,d) - k(b,c) + k(b,d)
    wedge    = k(a,c) k(b,d) - k(a,d) k(b,c)

Let C be the Gram matrix of mean signed document directions. On
ordered pairs from different linked groups only, compute the cosine
of K and C, with equal weight per linked group then equal weight per
distinct query pair within that group. For the difference of these
two cosines use the same C, mask, weights and random signs. Remove
each group from BOTH endpoints and renormalize when measuring stability.
Include removal of the largest group by pair count explicitly.

For 511 randomizations, reverse all preference directions of each
linked group with probability one half. A signal must be positive,
exceed its 95th percentile and stay positive after any one deletion,
on every training complement. The stronger claim for the wedge needs
the wedge itself plus its difference from contrast to pass. Report
both regardless. Deterministic smoke on complement 1 precedes full
run, not a tuning split. Shared complements are not replications.

If either representation passes, test actual finite Q64 action on
training material, retaining the other as a control. Neither this
alignment nor a policy that knows opposing query membership is a
deployable result. If neither passes, inspect the representation
bottleneck rather than fitting a more flexible student. Keep all
independent panels and production closed.
