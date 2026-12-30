# L1.142: can the source identify which existing answers are wrong?

Fixed development rosters and L1.141 coordinates only. No scoring or
training on historical held folds; no new supervision. Before reading
results, lock the following diagnostic, not a retrieval model.

Within each source, use the 28 exact incumbent rank-pair intercepts.
Let G be two columns: the positive incumbent score gap and the gap
divided by the RMS of eight centered scores on its question. Let X be
the eight historical contrast columns of L1.141, oriented by the same
incumbent order. Let y be +1 for incumbent agrees with human, -1 for
correction. Remove rank means. Project centered X and y off centered
G by least squares and compute residual cross dots with the same 1/512
normalization as L1.141. Report only linear adjustment, not conditional
independence. Verify rank-only decomposition before this step.

Predict in the other bank with (a) raw gap, (b) relative gap,
(c) rank-conditional direction from L1.141 dotted with target features,
(d) ordinary least squares on G, (e) ordinary least squares on G and X.
Use source labels only for fitting d/e. Check Frisch-Waugh-Lovell against
joint least squares. No intercept is needed at prediction because only
pairs with the same two ranks are compared. The models are diagnostics
requiring an incumbent slate, never proposed online rerankers.

For each error compare its score against every correct decision in the
same rank cell. Score 1 when the correct decision has a higher predicted
agreement score, 0 for lower, 1/2 for ties. Within a cell the two
disjoint pairs of a question cannot both occur, so controls always
come from other questions. Average over controls, then errors within a
question, then eligible error questions. Report exclusions, exact rates
and whole-question deletion sensitivity, removing correct controls too.
If a cell loses all controls it becomes ineligible. Use paired changes,
not independent counts. Five fits are not five datasets.

Require on every transform a positive gap-adjusted residual cross dot
and in both directions joint predictions strictly better than raw,
relative and gap-only predictions. Require positive joint minus gap-only
after any single target question deletion. Otherwise do not train a
rank-conditioned correction head from the present signal. Keep the two
banks permanently in development; no holdout, tuning, or cost claims.
