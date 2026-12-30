# L1.275: do angular neighborhoods transfer?

L1.274 improved both views on source but missed both transfers.
Change only the query feature family. Hypothesis: alignment to
particular encoder coordinates fits source-specific contrasts;
relative support from near and far atoms may transfer. This
is not an identification of the cause of any language gap.

For each active atom i, sort the other 63 by decreasing inner
product c of normalized frozen head rows, breaking ties by ID.
Use z = c * w_j / sum(other w). Sum z for ranks 1, 2:3, 4:7,
8:15, 16:31 and 32:63 inclusive; divide each by sqrt(bin size)
so an independent zero-mean contribution has uniform variance.
Center each column across slots. These features are unchanged by
common orthogonal changes of basis. No product, other query,
market or label is an input to this policy.

Fit the same L1.274 conditional objective and solver four times:
bands, scrambled bands, scalar sum of all z, and unweighted
bands (replace weight ratio by 1/63). Scramble via a permutation
shared by all slots of one query, from SHAKE256 of the sorted
little-endian int32 support, 63 little-endian uint32 keys in
ascending stable order. This keeps the full sum recoverable from
the same six parameters. The ablation destroys rank alignment
across distinct supports, not within a query. Same RMS design
and penalty convention by width. Replay L1.274 set as the fifth
model; include raw, reflected raw, no action, reversed bands,
and fair orientation. Keep 2.5% FP16 allocation and all L1.274
retention, reversal, hybrid and paired gates in both directions.
Equal movement and posting budget does not mean equal FLOPs:
the full pairwise query Gram and sort add encoding work.

Run 32 per site, replay the pilot before 2,048; freeze both
source models before either evaluation. Report actual training
and transfer ranks, not continuous proxy gains. No changes to
lists, splits, budgets or screen. TRAIN only. No US FIT,
L1.22, downstream reranker, release or deployment.
