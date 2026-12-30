# L1.156: where do finite exchange gains disappear?

Same historical FIT only. Recompute L1.155 training gains and confirm
the oracle ranks, counts and initial smooth utility. No changes to
comparisons, document scores, stable FP16 selection or shuffle.
For token inputs X centered on the training complement and training
VJP Z of finite utility, compare:

- Direct Z on training tokens only. Never grade as a student.
- Saved rank-one L1.155 results.
- Unrestricted X M with M = X_train^T Z_train.
- The only candidate: X times the ridge solution
  B = (X_train^T X_train + lambda I)^(-1) M, where lambda is
  trace(X_train^T X_train) / width. No sweep or held calibration.
- Same ridge on exactly the L1.155 shuffled action labels; also
  sign, frozen support and pinned Q64 controls.

All steps use pre-clipping training token RMS norm 0.01, then radial
cap 0.03. Log actual training RMS, cap hits, cosine to Z, predicted
and realized surrogate change and real rankings. This matches nominal
motion, not parameter count with rank one, or motion after clipping.
The matched full capacity comparison is the shuffled fit. Archive
both ridge matrices, means and normalization. Treat direct Z as an
existence diagnostic, not an upper bound. If direct and shared gains
are strong on training but not on held, do not increase capacity again
without testing whether the target transfers.

Keep all L1.155 ranking and cost conditions plus strict opposing wins
and net wins relative to L1.155 and the unrestricted step at all three
weightings, both scopes. Verify the fold 1 pilot on rerun.
No access to independent panels and no production or reranker changes.
