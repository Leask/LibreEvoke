# L1.73: can teacher ordering inside a human grade help strict decisions?

Reuse the L1.68 centered document model, L1.50 lexical calibration and
fold-specific L1.55 teacher. Do not use L1.55 out-of-fold predictions
from other folds as training labels. L1.56 softened already strict
preferences; here the strict targets remain unchanged. Add comparisons
only inside a query and human grade and between distinct proxy families.
Use only observed FIT rows with finite teacher scores. Same grade is
not known equality, nor is a teacher order an extra human judgment.

Train on strict ordinary preferences plus the auxiliary comparisons,
equal total weight for each task and component-balanced within each.
Use logistic probabilities of the teacher margin for the latter.
Controls change only that target: flat 0.5, reversed, or permute
the teacher scores within query and grade before taking differences.
Replay strict-only L1.68. Use the same 768-parameter document head,
mass limits, frozen ordinary training RMS, gain, 64 full Adam passes,
regularizer and FP16 evaluation. No supervision at inference.

Check block 1 before five FIT folds. Compare primary to flat, shuffled
and strict-only on pooled and component joint reversal wins and net.
Require all to increase, plus better than L1.50 and frozen, no linked
dual decline vs L1.50 and retention on ordinary and agreement (pooled
and component vs L1.50). Do not promote a control. No clean panel use.
Report support, task sensitivity and human wins rather than fidelity.
