# L1.168: does offset feasibility survive identity tying?

Historical FIT diagnostic only, no training targets saved. Start on
fold 1. Exactly replay L1.167's graph, then contract documents by
(1) strongest D384 atom or (2) ordered two strongest D384 atoms in
the same frozen fold encoding. Resolve ties by smaller atom ID.
Active documents are those in any of the three judgment tasks on
that fold. A contracted node shares a freely chosen single offset.

Repeat the single-target shortest-path feasibility test under all
previous protections. Within-node original wins impose no new
constraint; targets within one node cannot be recovered. Keep the
same 1e-10 band. Validate that no extra target is recoverable after
contraction. Bound searches by the largest required shortfall in a
batch; this decides feasibility, not exact slack. Report the number
of nodes, singleton nodes, feasible targets, and feasible targets
where *both* endpoints have at least two active products in their
respective buckets. Also report how many originally feasible
targets have both endpoints in such buckets.

Compare against seven fixed permutations of the nonsingleton bucket
assignments per fold and arm. Preserve every singleton identity and
the full bucket size histogram. Keep the actual comparison graph
and train/held split. Pool counts per permutation index, not just
the best null in each fold. The controls do not preserve degree
or within-component concentration. This is not a significance test.

Advance a feature-sharing hypothesis only if both-endpoint shared
rescues retain at least half of all L1.167 individually feasible
rescues AND exceed every matched permutation, both pooled and
outside fold 0. If even the count of eligible original targets
is insufficient, label this separately. Failure should distinguish
too little reuse from destructive tying. No student, offset fit,
unseen panel, runtime reranking or change in storage.
