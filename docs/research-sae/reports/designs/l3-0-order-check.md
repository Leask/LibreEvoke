# L3.0: independent discrete certificate for the same order constraints

2026-12-29 UTC, **post hoc** to [flow3001](../l3-0-flow3001.json).
No further supervision variants. The original primary-source gate failed.
The largest directed component had only ten documents. This permits
an exact verification that differs from the continuous offset LP.

On the same three complete sets of strict TRAIN preferences (not
training a predictor), compute the smallest total capacity of
preferences that would have to be violated by a strict, fixed ordering
of the observed document IDs. This is the minimum feedback arc weight;
no held-out data, no per-item scores, no actual sorted corpus or
deletion of observations. The result uses all the answers and cannot
be a model result or estimate of learned shortcut prevalence.

1. Repeat the six alias exclusions from TRAIN and the common collection,
   using independent digests and per-question dictionaries. Reverify f3001
   roots, query/document order, coverage, and the flow3001 receipt.
2. Reconstruct each graph from **all** judged endpoints. Replace a
   complete bipartite relation by a star with a fresh intermediate vertex.
   In joint use one for 3 over {2,0}, one for 2 over 0, no links for 1.
   Check the count of original edges, eligible questions, cyclic arcs,
   vertices in the largest document SCC, topics, f3001 groups, direct
   contradictions, and weights against the previous computation. Recheck
   that the component quotient is acyclic by an independent topological
   traversal, retaining isolated DAG edges.
3. Compute exact rational minimum violation mass by subset DP only on
   the nontrivial document components (size cap 10), without producing
   an ordering. Verify by exhaustive permutations on random small graphs.
   The answer cannot be below the sum of the cheaper orientations of
   opposed pairs or above the min of half cyclic capacity and the LP
   hinge upper bound. Report fractions and raw counts without extrapolation.
4. Keep the same CPU, isolation, receipt, input, disk and time rules as
   [the supply test](l3-0-order-capacity.md). Stop on any inconsistency.
   Do not change the original branch decision regardless of outcome.
