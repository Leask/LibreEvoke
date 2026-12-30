# L1.284: influence of whole episodes on the sign gap

In L1.283 the primary source sign lost net wins relative to
reflection in all four cells. Are just one or two historical
episodes enough to explain that? Keep all data and banks fixed.
No new scores, no selection or training. This is a finite
sensitivity calculation, not a holdout, p-value or confidence
interval. Start with L1.283 smoke prefixes (32 episodes per
site, 16 axes per bank). Then use all 314 ES and 404 JP
episodes and both 512-axis banks per source.

For each direction of transfer and bank compute the full
selected-minus-mirror difference for W and P, NOT the half
odd component. Every episode includes both opposing queries.
Exhaustively omit one source, one destination, two sources,
two destinations, or one source plus one destination. An
omission is a virtual subtraction only. Recompute membership
by strict W and P advantage over native and mirror on the
remaining source rows. Recompute mirror gaps on the remaining
destination rows. Average over the new source membership.
Count all subsets with multiplicity, including unaffected rows.
Empty membership is undefined, recorded separately and cannot
establish robustness. Verify the original L1.283 gap and count.

Report min/max defined gaps, tie-or-positive counts and empty
counts per stratum. Also give the minimum number of destination
episodes alone that would erase a negative sign gap, holding
the source fixed (largest negative contributions first).
W is secondary. Call P two-case stable only if strictly negative
in every deletion and the intact cell. Require all four cells
to call this a stable reversal at radius two. Even then, do
not invert a policy or interpret sensitivity as a sampling law.
If fragile, stop inferring a shared preference from aggregates;
if stable, test whether evidence agrees locally even where
the aggregate disagrees. In neither case mine more angles,
drop examples from training, or open US FIT or L1.22.
