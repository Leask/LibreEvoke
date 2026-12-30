# L1.178: condition token effects on the atom's usual response

Historical FIT only, pilot held 1 then all five. No per-item,
atom or family exclusions from L1.177. Recompute L1.173 heads
on the training side and verify original out-of-fold scores.

Use the previous document-centered unit token feature x, then
subtract its mean among all mapped TRAIN postings of the same
atom. A document has at most one such slot. No judgment required
to join the reference. Unseen atoms have zero background. Apply
the same transformation to TRAIN signed finite reward features
and to independently encoded documents. No extra posting, online
query conditioning or reranker. Do not rescale or edit the
frozen lexical and semantic baselines.

Training adjoint: for c = p * signed reward, subtract the
within-atom mean of c including zero-reward occurrences, then
apply the document-centering transpose from L1.173. Test this
identity on synthetic overlapping documents with missing slots.
Only scalar projections of the TRAIN feature means per head and
atom are needed at encoding. Select the maximal absolute weighted
sum as before and require unanimous sign. Keep the same FP16 edit.

Compare both corrections to either alone, L1.173, sign reversal,
and refitting with the same within-training-item token permutation
on corrected supervision. Require every training complement to
improve opposing W vs live. Only the both-corrected arm can advance.
Require historical W and P over every comparator by count, component
and link in full and outside 0. Retain ordinary and agreeing wins
vs live/soft/lexical on all axes; verify support and visits.
Report worst ordinary linked-group net and gross wins/losses for
all folds. A reduction in harm without ranks is not sufficient.
No new data, threshold sweep, panel opening or promotion.
