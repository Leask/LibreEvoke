# L3.25: can a new independent panel resolve retention as well as ranking?

2026-12-29 UTC. Lock after inspecting published cell totals but before
computing their dispersion or sample plans. No access to model inputs,
topic files, held-out labels, new datasets, Rio work or score changes.
Keep [series rules](l2-series.md) and [the TRAIN screen](l3-4-paired.md).
Unlike [L3.16](../l3-16-resolution.zh.md) this is a collection-design
calculation, not simulation of a specific rank swap on the T2 panel.

## Inputs and scope

Use the nine direction cells of [L3.23](../l3-23-priority.json)
(250b93591338dedf38f0224bd3041b1619342d1f49dbe54aaff68fea85030215)
and the fixed D192 Full and Semantic aggregate means from
[L2.72](../l2-72c-transfer.json)
(c25fda671da44d9becd48401f4cb7eca27ec0a6214a0d29c5aa08f1a1942ab4d).
No recomputing ranks or trying actions on any queries. Those exposed
FIT deltas are Full minus Semantic, **not** a new student minus either
reference. They are dispersion scenarios, not product or target effects.
No empirical distribution shift, family independence or gain is assumed
to have been demonstrated. Assess new public product sources by provenance
and family structure only. Do not import or sample their data.

## Question and assumptions

Can a design adequate for nDCG be inadequate for maintaining R@100 even
with relatively few recall changes? Bound the empirical population
variance for each endpoint separately using cell counts, signed sums
and [-1,1] changes. Treat gains as [0,1], losses as [-1,0] and ties
as [-1e-9,1e-9] as in the prior. Relax strict boundaries. Check
denominators, global mass, orientation and source pins. Treat printed
aggregates as measured quantities with binary64 uncertainty, not original
exact row sums. Independently verify the interval by finite enumeration,
degenerate cases and the mean identity. No individual or joint inference.

Use [topic design](https://link.springer.com/article/10.1007/s10791-015-9273-z)
as motivation. For **one contrast and one panel**, report nominal 80%
marginal power sample sizes under an iid paired normal mean, known
variance scenario. Plan ranking with true +.0075 and both point >=.005
and two-sided 95% lower >0. Plan recall with true 0, then -.001 and
two-sided 95% lower >=-.002. These are hypothetical effects; only
dispersion is borrowed. Also compute equal domain weighting with equal
sample counts in each of two independent hypothetical domains. Compare
both ends of the variance range. Flag if even the favorable approximation
exceeds 2,048 independent units per domain. Only call one requirement
dominant if intervals do not overlap. No replacing the actual grouped
percentile rule, extrapolating a winner or using this as joint power.

Separately model iid families with one representative each: zero change
unless a family has a full recall loss. At the -.002 boundary evaluate
the probability of seeing zero losses, and the exact one-sided upper
bound with tail .025 after zero, for 261, 480, 1,249, 1,814 and 2,048
independent units. Also show twenty repeated observations per family
cannot fix this risk. Verify the minimum integer count by integer
powers. This is a limit example, not a claim that a dataset comprises
that many independent families, that boundary equality fails, or a
new acceptance rule. Report the implication for fresh data collection
and for preserving recall in training. No new proxy model or label use.
Use one CPU thread, standard library, no generated data files.
