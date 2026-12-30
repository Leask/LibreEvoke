# L1.105: is a one-swap target portable even before training?

Mechanism check only. L1.104's 91-dimensional peak selector did not
survive controls. Use historical FIT and each outer block's original
L1.50 weights and train-only DF cap. No student, fresh labels, threshold
search, deployment or claim of independent validation. Block 1 then all.

Randomly partition sorted unique proxy families across FIT into two
balanced halves once (seed 110105). Within each query independently
choose one legal L1.101 action or no change using only one half, then
reverse roles. Each action is therefore scored both where chosen and
across families. No query decision can see the other half. Ignore
cross-half comparisons, count exclusions. Do not call this a
production policy: these are separate, privileged query encodings.

Primary: maximize the count of strict Qwen orders newly respected
minus those broken over ALL unordered pairs of that query's observed
products in the selection half. No gold order or gold pair membership
as direct input; the inventory itself was collected for evaluation.
Abstain if max gain <= 0. Break ties by existing move order. Permute
teacher scores within this half and query for a null. Also compute
a matched teacher and a human diagnostic on exactly the same unique
strict sides from the three panels within that half. These two methods
are privileged even in their choice of comparisons. No frequency
weight from repeated edges. Teacher ties contribute zero. Compare to
removing the primary's chosen outgoing slot only (same firing).

Before viewing held outcomes, record actions. Across halves audit
whether the chosen move can change any pairwise margin, any strict
ordering, and whether its net change in source-specific wins is
positive, negative or null. Count when another positive action exists
on the opposite half; distinguish absence of effect from wrong sign.
For evaluation use actual FP16 rebuilds, simultaneous moves, each
within-half human comparison counted once per condition; pooled W,
net P, component and outside block zero; ordinary and agreement too.

Require the primary to improve W and P vs no change, shuffled and
removal, pooled and component on other families, improve both pooled
outside zero vs no change, and not degrade ordinary or agreement pooled
or component. If even the same-side human selector's decisions do not
transfer, do not grow a student trained to copy those targets. Inspect
whether reversals were reachable across both halves before deciding
whether to change the action or the supervision.
