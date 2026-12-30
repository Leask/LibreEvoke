# L1.63: measure actionable supervision under the fixed L1.62 budget

No additional training, no new panels, no new budget. On historical
FIT enumerate the same feasible triples. Reference is deleting the
three weak slots with greatest opposing training DF. For each held
comparison compute the minimum and maximum margin over all feasible
choices. Count rows where the strict result can change and how many
additional joint successes are individually reachable. The latter
is an optimistic bound: each question chooses independently.
Compute the same figures when membership relative to the reference
can change only for (a) IDs seen in training weak slots, (b) IDs with
a nonzero single-deletion label at least once on the training side.
Never use held grades in membership gates.

Also replay the L1.62 privileged single-deletion additive reference
and choose, with privileged access, the exact feasible triple with
best mean single-side human accuracy (equal ordinary/dual mass) per
query. Use cost then stable order for ties. Not a joint optimum or
an encoder. Retain 14,987 and 516,741 denominators and report
component and pooled wins and net. Check actual results against
bounds. If even the ideal opportunity is tiny do not spend training
budget chasing a pruning objective as the main ranking solution.
