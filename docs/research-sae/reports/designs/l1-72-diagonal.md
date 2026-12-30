# L1.72: does atom identity within a query token matter?

Do not expand the number of trainable parameters. At every existing
query slot of atom j with original peak input h use the diagonal
sensitivity of the preactivation to rescaling the centered hidden
coordinates, (h - b_dec) * W_enc[:, j]. Normalize each feature row
to unit RMS like L1.69. This is a feature, not a claim that rerunning
the top-k head after a coordinate change would keep its support.
Reuse L1.68's ordinary fit, query-mass centering, limits, optimizer
and step count. Replay L1.69 with saved weights. Do not alter documents.

Compare with the identical normalized features assigned to the wrong
atom within each token, global permutation of dictionary columns
(one fixed reassignment preserving ID consistency), W alone, and
h minus b_dec alone. Keep the same query/posting ordering, token
counts and feature width across arms. Only the new diagonal feature
is primary. Fit once per fold, no hyperparameter search.

Use historical FIT, block 1 smoke then all five. Report reversal
component and pooled joint wins and directional net against L1.50,
frozen, token replay and both permutations. Require improvements on
all four measures, no linked joint decline vs L1.50, and component
and pooled ordinary and agreement retention vs L1.50. Record fold
counts. If permutations are as good, no basis for attributing gains
to atom semantics. No clean panels, reranking, online changes or
production artifacts.
