# L1.17 addendum: does a witnessed improvement transfer?

Exploratory after the [initial study](l1-17-step.md). The cross-fitted
ridge did not win. The small A2 net-win rule beat its joint placebo.
Do not change the primary decision, train a student, or touch held-out
datasets. Repartition the same FIT population 11720..11727 with 28
folds each. No checkpoint, seed or cutoff selection on B.

Keep the A2 rule unchanged: positive strict net saves, least harm then
smallest amount. Replicate with new assignments. On that exact proposal
pool isolate gate and dose via the same exact query-level permutations;
also condition the joint placebo on whether *any* strict A2 comparison
actually flipped at either forward dose. This distinguishes a preference
signal from identifying queries near a boundary. Keep a reversed arm.

To test whether scarcity is upstream or downstream, separately merge
T into A1 or A2, including cross-pool comparisons inside the enlarged
role. The other role and B are unchanged. No model training in this
diagnostic; T is simply another set of families disjoint from B.
Preserve all B rows and verify original action parity before running.

For each arm, separate no direction, no evidence, no actual flip,
explicit veto, half and full. On each of the last three *inactive*
states (no evidence, no flip, veto), force the proposed direction at
half and full while keeping every other action frozen. Also compare
moving all rejected at half in reverse. Compute a loose hindsight
ceiling by giving each eligible B side its own choice among no move,
half and full; allow sign reversal separately. Never use these outcomes
to select a policy. Preserve the distinction between individual-side
capacity and a single shared step per query.

Interpret positive evidence only if reproduced relative to frozen and
the corresponding matched control, lower endpoints and pooled signs
positive. Gate and dose are separate hypotheses. A gain from pooling
may reflect more comparisons or different endpoints; not a new corpus.
