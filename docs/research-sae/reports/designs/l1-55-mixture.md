# L1.55: test whether an offline target improves residual preferences

After a failed semantic transfer, stop modifying document amplitudes.
Use only historic FIT. Verify previously cached WeMM and Qwen raw
scores, frozen sparse and L1.50 lexical results. No online models or
new labels. This is a teacher feasibility screen, not a student.

For every outer block, reconstruct its training-only L1.50 role
model and use THAT same model for training and evaluation rows.
Do not pool cross-fitted features for stacking; those could encode
information from the held block via other folds' coefficients.
Fit nonnegative linear coefficients on the L1.50 score and two raw
teacher scores. Use component-balanced ordinary and dual-side
logistic loss with equal task weights. Divide each margin column
by its weighted training RMS. Penalize .001 times squared norm.
No thresholds selected on evaluated outcomes. Compare against
single teachers, L1.50, frozen, omitting either teacher, leaving
out the sparse input and training with ordinary only.

Precondition for pursuing an expensive distillation trial: over
L1.50, pooled and component ordinary, dual wins and signed net must
improve, ordinary paired component and linked lower bounds > 0.
Report dual uncertainty and compare to cheaper single teachers.
Preserve strict raw ties. Do not open a new panel for this oracle.
