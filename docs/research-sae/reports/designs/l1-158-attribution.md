# L1.158: exact conditional value of each slot decision

Attribution only, no learning or model selection. Reconstruct L1.157
single decisions on historical FIT with the frozen L1.156 matrices
and replay the scores, swaps and traffic before attribution. Fix the
same query mask for every policy except staying at the paired zero.

- Both choices uniformly random among all 8 x 8 actions.
- Keep only the chosen outgoing atom, uniformly average over entrants.
- Keep only the chosen entrant, uniformly average over outgoing atoms.
- Make both trained choices (the original L1.157 student).
- Always swap the adjacent ranks 64 and 65 on this mask.

Include the chosen atom in each uniform distribution. Use the exact
change in scores per action and strict comparison probabilities, not
averages of scores. Draw once per query and independently between
different queries. Verify opposing and agreeing rows have distinct
query IDs. Aggregate the two sides as in L1.107. Report expected W
and P at row, component and linked weights; ordinary and agreement
retention; posting traffic expectations, not matched latency or DF.

Decompose the student's difference from staying into the expected
change under both uniform choices and the two order-averaged marginal
values (Shapley split) of learning each side relative to that control.
Also compare directly to the adjacent swap. Calculate separately on
training complements and held linked folds, pool only the latter.
Precondition for pursuing either side alone: positive W and P
contributions under all three weightings in both held scopes.
Inspect conditional deficits. No significance claim, no independent
panels and no promotion. Run fold 1 first and verify its full replay.
