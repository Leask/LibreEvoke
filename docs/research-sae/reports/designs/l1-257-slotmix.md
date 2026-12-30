# L1.257: interaction signs versus slot leverage

TRAIN mechanism test only. Freeze both rank-ten interaction
projectors of L1.255. Use L1.251 H and B, and C = H - B. Replay
L1.256 on the same lists with the same Q64, FP16 allocator and
mass. Two sites independently, 32 then 2,048 queries per site,
both directions on disjoint families. No US FIT or L1.22 access.

For each query draw one fixed column permutation of an order-64
Sylvester Hadamard matrix (seed 125701, market index, query index).
Share this design between banks and directions. For each row
use its signs as the diagonal of S, and use B + SPS C. This holds
rank, spectrum, leverage and absolute entries of P fixed. Row zero
is the exact L1.256 interaction arm. Average actual ranking metrics
over the 63 alternatives, never choose the best. Separately apply
B + diag(P) C, the exact average direction across all 64 rows,
and B + (10/64) C, the trace-matched uniform shrinkage. Neither
shrinkage control is a rank-ten projector. The sign controls need
not stay orthogonal to the old features; this tests the value of
the full original orientation, not causality of an individual edge.

Use the L1.251 paired screen on held strict accuracy and nDCG@10,
averaging sides per query before resampling (2,000 replicates,
both means and the fifth percentile of each composite contrast
positive). For orientation require the original to beat signed,
leverage, uniform and B. For location require leverage to beat
uniform and B. Each hypothesis must independently pass both banks
in both markets. Each alternative is an independent application of
the same allocator, never a voting/reranking method at inference.
These screens cannot reverse L1.256's failed student gate. If both
fail, stop pursuing the interaction projector and test a different
source of query-specific supervision. Archive all per-mask scores
and permutations for independent replay.
