# L1.110: predicting signed document response without seeing products

Use the original full historical FIT, not the two partial panels. Smoke
block 1 and replay in all five training/held complement splits. Do not
open any confirmation data. No reranker, new postings, refresh or tuning.

Deduplicate the strict sides of dual, ordinary and agreement, preserving
human order. For each training query average

    Y = sigmoid(-margin/t) (D_winner - D_loser) / t

over all its sides using fold-specific L1.50 scores and train RMS t.
Every dictionary column receives a target, even if absent on the query.
Zero rows stay zero. Validate the sparse operator against direct L1.109
derivatives. Controls: replace sigmoid by sigmoid minus one half (score
only, same pairs), learn from permuted query assignments (111001 + fold)
or retain only the mean Y. No held product statistics enter fitting.

Pool frozen L1.103 peak token states by original Q64 mass, L2 normalize,
center on training rows, fit a multivariate ridge with unit penalty and
unpenalized intercept. Evaluate only relevant columns of the equivalent
linear head. Held inference needs just frozen query features, training DF
and fitted weights. For each L1.101 legal swap predict new weight times
entering response minus old weight times leaving response. Pick the first
highest positive predicted decrease, otherwise no move. Also remove only
or choose the nearest DF alternative for that same exit. Freeze choices
before computing held derivatives and ranking.

Screen entry signal using L1.109 within-exit centered cosine and mean
product vs true gradients (empty or null = zero). Require both positive
above mean, permutation and score-only, by query, component and outside
block 0. Separately record full-action predicted alignment and realized
derivative. Report all W/P, gross flips, actual train/held posting deltas.
Require dual W/P up pooled and component-weighted vs L1.50 and every
control, pooled up vs L1.50 outside zero, ordinary and agreement wins
not down pooled or component vs L1.50 and no extra postings. Diagnose
whether the failure is entry discrimination, exit selection or conversion
to actual wins before increasing capacity. No confirmation claim.
