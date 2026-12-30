# L1.108: count direct, repeatable reversal witnesses before another fit

Use L1.105 fixed FIT family halves, not another random split. First block
1 then five blocks. Separately inventory each training fold and each
held fold, always rebuilding lexical scores and legal DF from the
corresponding training partition only. No model fitting, held-label
transfer, online teachers or confirmation panels. Reconcile held safe
counts with L1.106. Report queries, components and linked groups. Never
sum overlapping train folds as independent observations.

For one query change at most one eligible slot, partner fixed. A safe
action in both halves must introduce no strict loss in either half on
any observed strict side, and have a positive gain in each. This is
conditional on within-half comparisons, not safety on the whole panel.
From that same set count actions rescuing a failed reversal side with
partner already right, in either half or both. Count again requiring
that dropping the chosen outgoing slot alone does not rescue that side.
Also require separately that no allowed single deletion could do so.
These last tests attribute a win, not a causal ranking effect overall.

To distinguish poor coverage induced by halving from weak underlying
support, use the entire unsplit panel for a deliberately optimistic
screen. Ignore all harm and ask if any one legal move gives two
entry-specific rescues for the same query with no proxy family shared
between the two product pairs, across four distinct families. Check
also if two such product pairs even exist without a shared action.
Measure the single-witness supply too. This is not an upper bound on
multi-move or simultaneous two-query learning.

For a further shared-head pilot require a modest engineering floor:
at least 25 queries and 10 linked groups *in each train fold* for
safe rescues dependent on entry in both halves. This is not power for
confirmation. If even the unsplit optimistic version misses that floor,
stop seeking strict replicated one-move labels, not merely this split.
Do not infer general impossibility or make a new split to force a pass.
