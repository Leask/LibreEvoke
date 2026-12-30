# L1.54: transfer position roles to a fixed semantic support

Historical FIT only, contingent on both L1.53 coverage gates. Train
on four blocks, score the held block. Block 1 smoke before full.
No newly predicted positions for missing or ambiguous peaks. Keep
semantic query weights, lexical scores and document atom IDs fixed.
Retain the document's positive mass before rounding: for mapped
atoms use w' = w * (1 + (b[role] - mean_d(b))/16), with mean_d
the w-weighted average over mapped slots. Only the document changes.
As each b is in [0.25,4], the relative step is at most 23.4375%
before rounding. Preserve each original slot if rounding to FP16
would violate positivity or a 25% cap. Record original vs final
mass drift. This is not an exact integer-budget claim.

The three score derivatives are Q times the corresponding centered
document columns divided by 16. They sum to zero, so use the
calibrated L1.50 ordinary objective with the unchanged hybrid in
the offset and these three columns instead of lexical roles.
Training sees only training labels. Controls: identical training
on permuted role IDs among mapped slots per document, apply the
learned weights to those permuted IDs without retraining, invert
the learned step, and use the joint ordinary/dual side loss.
All still use the same sparse footprint. For interaction diagnostics
add the primary step to the fixed L1.50 lexical score (do not refit);
compare against that calibrated reference, not just frozen.

Primary must improve pooled and macro ordinary, joint and signed
orientation vs frozen and beat the trained permutation on those
outcomes. If this fails, do not open any new panel or tune step
size on the outcome. Compare the learned role ordering with the
lexical one. Paired uncertainty is required before promotion.
