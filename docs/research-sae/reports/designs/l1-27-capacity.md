# L1.27a: is a common-atom split even useful?

Use L1.25 historical FIT only, no new labels, no L1.26 teacher scores.
A binary child ID preserves one posting per original slot but can
eliminate collisions. Focus on the strict case where both queries
and both documents activate the same atom. Bound how many losses
could be repaired by a clairvoyant split that keeps both preferred
matches while removing both crossed matches for every such atom.
This is exact per rectangle for that intervention, not achievable
as a shared policy and not an upper bound on changing other slots.

Count support, rescues, opportunities requiring multiple changes,
and training availability per held fold (>= 1, 4, 8 distinct training
components sharing each atom). Do not weight by repeated slots.
Use 4 as the primary support diagnostic. If an oracle with this
minimum buys less than 1pp macro, do not fit per-atom routers.
No corpus or title changes. Never use evaluation decisions to choose
individual atom IDs. L1.26 inference can run independently.
