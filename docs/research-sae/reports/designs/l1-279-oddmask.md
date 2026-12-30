# L1.279: isolate attainable rows and preference-odd supervision

L1.278 attributed most of each source's signed reduction to
locked episodes; sign-even drops also exceeded half. Neither
observation implies these gradients should be removed. Run a
2x2 TRAIN intervention on L1.277's common ray, not a new split.

Keep the ordinary loss, both temperatures, scale, penalty,
two-ray solver and tolerances fixed. In source reversal loss
B compare all episodes vs only those where W or P can change
on the L1.216 grid. The test is invariant to a joint reversal
of labels. Compute masks from raw codes before normalization;
interpolate no ties. No private pairs in training. Never use
the mask to drop any evaluated case or condition a query.

The second factor subtracts from B(b) the linear term g dot b
where g averages the zero gradients of the observed and fully
reversed objectives on the SAME rows. Thus only the signed
difference gradient survives at zero. The Hessian, regularizer,
and strong convexity are unchanged. Away from zero this is
not a purely odd loss. Optimize each task's fraction against
its own individual optimum and compute a global ray certificate.
Do not compare fractional gains across different B losses as
ranking evidence.

Record joint = both, duals = mask only, average = odd only,
bands = neither (exact replay of L1.277), shuffle = both
but with target signs permuted among reachable source episodes
(seed 127601). Keep the natural strength, mirror, no-action,
primary mirror and fair controls. Before expanding, replay 32
source lists and episodes per market; full fit before any
destination evaluation. Require all certificates and L1.277
rank and retention gates across both transfers. Also report
in-source actual W, P, private and ordinary metrics, as well
as the original unmasked data losses. If source W or P declines,
do not claim the intervention aligns objectives. If only one
factor helps a market, do not pick a winner after inspection.
No US FIT, L1.22, reranker, deployment or publication.
