# L1.106: the full set of transferable one-step targets

Same FIT data, locked L1.105 family halves, teacher, legal actions,
and strict comparisons. Reproduce all four L1.105 source / transfer
tallies per fold before interpreting. No retraining, independent
validation or inference recipe. Smoke block 1 then all.

For human and full Qwen objectives count queries with neither, one or
both halves admitting a strictly positive action. Within both count a
shared positive action, a shared strictly positive maximum, and whether
there is a shared positive action with no strict loss on either panel.
The last test checks the original strict votes directly, not the net.

For each direction with source maximum > 0, compare the first maximizer
(L1.105), the exact mean over all tied maximizers, and uniform over all
strictly positive actions. Measure probability of opposite net gain,
net loss and expected opposite net votes. For the tied set compute the
exact uniform null over all legal actions, and the null that matches
the tied set's removal frequencies but picks a legal incoming atom
uniformly conditional on the removal. This matches outgoing identities
and activation counts, not entering DF. Count the directed opportunities
for successful tie-breaking even if not chosen. Also score source
Qwen decisions against human opposite outcomes. Condition on source
eligibility only, not on whether the other side has a positive option.

Require mean net votes for the uniform tied set > 0 and higher than
both nulls across queries, equal component means and outside block
zero, plus higher probability of positive votes than the conditional
null in those summaries before treating incoming identity as promising.
These are mechanism diagnostics on single sides, not dual ranking gains.
If the common set exists but this rule fails, do not tune tie selection.
Check which part of each swap transfers before training further.
