# L1.112: does the encoder span transfer evidence across distinct atoms?

Historical FIT only. Replay L1.110 raw slope and intercept. Keep its query,
labels, legal set, cost, one positive move policy and offline ranking.
Small block 1, then all five folds. No threshold search.

Let E be the column-centered 32768 x 768 frozen SlideOn encoder dictionary.
Construct orthonormal columns U spanning E by Cholesky whitening, verify
orthogonality, and set P = U U^T without materializing P. For response
matrix Y and centered ridge kernel K, predict

    mean(Y) + K Y P.

This is the least-squares projection of each query-specific correction
onto the frozen encoder span, not the token perturbation of L1.72.
The prior remains unrestricted. Compare diagonal P alone, raw identity,
prior, a dictionary row shuffle within train DF power-of-two bins
(seed 111201 plus fold, separate zero), the L1.110 query-label shuffle
and the score-only slope. All start at the same human training prior.
Keep nearest-DF entrant and removal-only controls.

A true transfer must not be due to self columns, common atom bias, or
sensitivity to DF. For the real, dictionary-shuffled, query-shuffled and
score-only slopes also compute K Y (P - diag(P)) on candidate columns.
At a fixed exit, center within legal entrants and remove the direction of
the centered prior from each action vector and the held true gradient
by orthogonal projection. A zero direction contributes zero. Require
positive cosine and mean product above all three nulls by query,
component and outside block 0. Test only after freezing actual picks.
Also report unmodified full-policy alignment, active count, DF,
strict wins, net wins and losses. Require the usual dual W/P gains vs
all arms pooled and by component, outside both up vs L1.50, ordinary
and agreement held pooled and by component and no DF increase.
No held evidence is used to decide whether or how much to move. If
cross-column evidence fails, stop treating the frozen dictionary span
as the remedy, even if some pooled count improves.
