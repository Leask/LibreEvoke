# L1.184: conditional likelihood of a protected set of correct slots

Historical FIT only, pilot held 1 then all five. Reconstruct the L1.183
TRAIN assignment and intersections, verify counts and signs. Only the
TRAIN fit sees items selected by the protected solution. At held inference
give every model exactly L1.182 eligible's selected items and signs, not
the TRAIN oracle or any held relevance. All choose among first maxima
of tokens, edit once at 25% inward FP16 and keep visited postings fixed.
Reproduce original eligible scores from signed actions.

Use L1.171 fixed regularization and TRAIN corpus features on the
candidate list plus a unit peak token vector. Two sign-specific linear
heads, one per active item's fixed direction. Equal item weights.
The candidate minimizes negative log summed probability of interchangeable
positives; compare original one-hot, uniform target on the same set and
a within-item random subset of matched size. Zero initialization, same
solver, tie by candidate order. No hyperparameter sweep. The set loss
need not be convex. Report hit count and TRAIN replay with known item
assignment separately. These are conditional diagnostics, not a student
TRAIN gain.

Require actual held W/P by count, component and link on both scopes
strictly above single, random, uniform, unchanged eligible and all
other prior arms. Retain ordinary/agree on all axes vs live, soft,
lexical and unchanged eligible. Show visibility and gross W flips.
On failure do not expand on mere label accuracy. Even success would
still require ordinary deployable TRAIN checks and untouched validation.
