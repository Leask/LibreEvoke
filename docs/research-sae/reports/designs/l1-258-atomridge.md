# L1.258: learn a signed context correction per active atom

Do not reuse L1.257's failed document interaction space. Unlike
L1.226 (three global coefficients per query) or L1.252 (one shared
coefficient per feature), give every supported atom its own response
to each other input atom. Only TRAIN sources from L1.244/245/251.
Train ES to score JP and vice versa. Prefix of 32, check 256 and
then use all 2,048 source lists. No sweep. Frozen positive FP16
Q64 and documents; no online supervision, peers or reranking.

For each atom i, collect source queries firing i in list order.
The response is H_i from L1.251, averaged over two disjoint halves.
Include zero responses. Regress on the binary identities of the
other 63 active atoms, each scaled by 1/sqrt(63). Fit an unpenalized
intercept and ridge penalty one on the slopes (sum of squared errors).
The primary student is the fitted conditional deviation from the
atom's training mean. A singleton or unseen atom has zero deviation.
Store dual coefficients; compile slopes offline into a sparse ordered
pair table, no source queries or products at inference. Report
coefficient support and memory, not production latency.

Controls: the atom mean alone; mean plus deviation; same contextual
residual trained using native-far B rather than H; cyclically shift H
by floor(n_i/2) inside each atom before training the same residual;
native strength, its reflection, unchanged, reflected primary, and the
expectation of flipping each primary sign independently. Use nearest
integer priorities at 2^32 absolute resolution, stable atom ID ties,
strength for a fully null prediction. Use the L1.216 allocator.

Lock all predictions before scoring. Check held whole-list strict
accuracy and nDCG@10 on the other market and its separate L1.211
reversal set (both correct W, W minus both wrong P and private
comparisons). Require the primary to beat all controls separately
in the first four, not lose private to unchanged or strength, in
both directions, before considering US FIT. Report paired lower
tails for held list differences as diagnostics, never use them to
relax a failure. No L1.22 access. Sanity-check single query replay
and keep all changes offline.
