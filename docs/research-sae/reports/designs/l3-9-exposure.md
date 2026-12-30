# L3.9: when a query repair changes who else gets retrieved

2026-12-29 UTC. Retrospective accounting on two **already inspected**
aggregate receipts; prospective method, not a new panel or approval to run.
Keep [L3.4](l3-4-paired.md) and its independent gates unchanged.

## What would change the direction?

In [L3.0](../l3-0-joint-results.zh.md) separate the net change of
designated positives from all other positives. The saved displacement
columns in [the source](../../../../scripts/l3_target_credit.py) refer
only to the former. For **all eight** cases, restore exactly their
recorded displacement holding sibling contribution fixed. Also report
restoring *all* observed sibling drops to baseline while retaining sibling
gains. Neither intervention is a ranking nor a bound on retraining. A
negative second sum means the specified two accounting repairs combined
still miss break-even. Report how many of the original group-bootstrap
draws must have a negative first sum using only marginal upper quantiles;
do not claim a CI for a sum or for a new population.

Separately compare maximum simultaneous repairs in [L3.1d](../l3-1-first-transport.zh.md)
at spent vs unrestricted transport. Different corpora, no pooling. No
old 531-question re-selection, no independent data, new model choice or
claim that every missing pair requires a different dictionary.

## Hypothesis and objective

A query-only shared map can learn to spend mass where it improves displayed
human comparisons **without gratuitously displacing other heads**. Do not
imitate a fixed list as negative labels. Use a rank-decision penalty in
training only. Unlike [L1.270](../l1-270-movespo.zh.md), the decision
is a document permutation, not a transport vertex. Unlike
[L2.71](../l2-71-guard.zh.md), allow benign movement of deep documents;
re-evaluate every eligible competitor on each update. Do not infer that
preserving the old list is always desirable.

Use [SPO+, Proposition 3](https://arxiv.org/pdf/1710.08005#page=18)
in maximization form. The fixed reference is the old hybrid, NOT ground
truth. For scores s, E(s) maximizes discounted exposure dot s over
permutations of the nDCG@10 discounts padded with zeros. Average discounts
over exact ties. Keep only documents with positive baseline hybrid score:
support, lexical offsets and positivity must be unchanged throughout.
No positivity filter on the auxiliary z. For baseline b and student x:

    z = 2x - b
    H = (E(z) - E(b)) dot z
    gradient w.r.t. x = 2 (E(z) - E(b))

Substituting E(x) into the maximum gives H >= (E(b)-E(x)) dot b
+ 2 (E(x)-E(b)) dot x, both nonnegative. Convex in scores, not
necessarily in parameters. H is invariant to a common score translation
on that support. It may protect old mistakes, cost a non-crossing motion
or miss large rank damage near a tie. Test all three. A cutoff-only
ablation uses a flat top ten (same sum of discounts), not another K.

Separately audit worst *possible* normalized exposure loss, not observed
quality. For each m sort E(b)-E(x) descending, take its top m sum divided
by the ideal discount sum for m relevant documents and maximize over m.
Include zero via an all-relevant assignment. For binary gains this is
exact by rearrangement; for arbitrary nonnegative gains apply the same
inequality to every threshold set and integrate. No positivity, grade
or conditional relevance inference is made about the unjudged documents.
A zero-score document omitted from both lists can only enlarge a positive
denominator or leave it fixed. This test is not a training target.

## Next small falsifier, conditional on separate resource and data review

No fits on Rio in this step. No changes to the frozen retrieval plan.
Only after its primary readout, separately lock the implementation, data
join, telemetry, budget and resource limits. Use only the already exposed
T2 256 TRAIN questions, L3.2 group folds and seeds. Within each fit
build a bank of five displayed documents per **training** question only.
Reject cross-fold roots, duplicates and any unavailable identity or BM25
offset. Never substitute zero for unknown lexical evidence. Verify every
self-slate logit against the pinned reader. Do not load third pairs,
further FIT topics, depth or general panels. A bank of up to 960 documents
is not a full corpus; no selection or promotion from this check.

Use frozen Q64/D192, token states and dictionary rows, training-fold
hybrid scale and temperature. Learn a shared bilinear map adding to log
query mass, with original mass, 0.0001 of each original weight reserved.
Use mean softplus on four known fine and four coarse margins plus TV
and the decision penalty, each coefficient one, temperature-normalized
scores. Always include all five displayed documents in the decision
permutation. Compare no guard, flat K=10, discounted K=10 and displaced
control (rotate rank-risk document sensitivities one active key at
fixed baseline offsets; never move labels). Keep the human loss, TV,
architecture, initialization and schedule identical. Use the same
zero start, batches, seeds and 64 updates per fold. Before any real fit:
eight epochs, PCG64(seed) permutation per epoch, eight batches of 24,
mean gradient, Adam (.005, .9, .999, epsilon 1e-8 outside the root).
The displaced control rotates column contributions (hit times baseline
weight) before dividing by the receiving weight; the old score is fixed.
Count the no-descent certificates separately. If g is the derivative of
the human loss at the old weights over active keys, M the total mass,
then M times (max g minus min g) <= 1 certifies that no movement can
improve the human loss plus unit TV: convexity in weights bounds the
human gain by that factor times TV. The guard starts at zero and is
nonnegative. A subgradient step need not be a descent step at zero.
This is a limitation of the objective, not evidence against retrieval.

Compare to no
movement and also contract all predicted rays per question to the
smallest realized TV across arms. Contraction is diagnosis only; never
use a label or the fresh corpus to set inference budget.

Before interpreting any effect require each final full-training
objective no worse than its zero-map baseline, finite gradients and
nonzero guard activity; otherwise diagnose optimization or insufficient
exposure, not learned safety. Report every seed, actual TV and equal-TV
fine/coarse repairs and breaks, raw ranking drift and worst exposure
loss. Require strictly positive fine net differences in every partition
against all three controls at both budgets, no pooled coarse loss vs
frozen and smaller mean pessimistic exposure than no guard at equal TV.
Otherwise shelve this mechanism, not increase penalties or grid search.
Passing permits only a separately locked full-corpus transfer test.
A narrow shared bias preserving the old order at the expense of correcting
it is a failure. No scoring of a bank, teacher or extra stage online.

### Adversarial check after the four-arm dry run

2026-12-29 12:50 UTC. The first synthetic controls **failed** as described
in the [accounting and report](../l3-9-exposure.zh.md). Preserve the four
original arms. Suspend their proposed real pilot as a main direction:
the penalty can make even a tie with a known loser more expensive than
the entire initial objective. Do not hunt for a smaller coefficient.

Separate analytic control, not an extra L3.4 arm or a promotion rule:
freeze all five disclosed logits at the old scores **only inside the
penalty**, not inside human supervision, the actual retrieval or any
readout. Keep measuring unjudged movements relative to the old displayed
landmarks as well as each other. A displayed-only change must cost
exactly zero and return zero penalty gradient on those five logits.
A common motion of the rest across the anchored slate must still be
detectable. Reuse the two algebra controls verbatim; do not confuse
identical performance to no guard when the background cannot move with
evidence of a better model. Construct an adverse displayed-only drop and
report it as a blind spot. Before a real study, identify which costs are
suppressing supervised repairs and how many topics could actually exercise
the background term. Never treat a displayed score as protected by this
masked objective.
