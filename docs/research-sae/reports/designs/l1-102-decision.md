# L1.102: choice versus abstention

Replay locked L1.101 on historical FIT. First fold 1, then all five.
No fitting, choosing thresholds, or reading confirmation labels. Compute
predictions and replay the actual L1.101 postings and outcomes BEFORE
measuring held local counterfactuals. For each eligible query, force the
argmax even when negative, separately for learned and within-query
permuted fits. Record the sign of the deployed decision independently.
Counterfactuals only: the other query remains unchanged, so these numbers
are not simultaneous retrieval results.

Choice: compare actual utility at argmax with (a) the query's mean over
legal actions, (b) the other legal incoming slots given the same outgoing
slot, (c) argmax of the permuted fit. L1.101 utility includes the local
change in reversal wins, net direction, ordinary and same-winner wins in
equal proportions. A singleton contributes zero difference for (b);
count it. Report query means, component means and query means outside
block zero. Preserve tied outcomes. Record forced gains, harms, nulls.

Abstention: measure correlation of predicted maximum with its own actual
utility using midranks, centered and scaled within fold, and separately
within fold x floor(log2(number of legal actions)). Pool standardized
pairs by query (omit constant strata, report coverage). Report each fold
and nonzero folds separately. A useful action ranking must be positive
on all three choice contrasts in all three summaries. A useful firing
score must be positive with and without size control on pooled and
nonzero folds, and beat the permuted head on the size-controlled statistic
in both populations. Descriptive filters, not significance tests.

If choice alone passes, use inner out-of-fold decisions for calibration.
If neither passes, retire this feature set, not the entire exchange idea.
If firing alone passes, separate outgoing vs incoming evidence and test
new input features rather than tuning the threshold. If both pass, replay
calibration only with training-side data. Never promote based on this audit.
