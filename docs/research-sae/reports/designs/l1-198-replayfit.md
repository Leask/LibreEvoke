# L1.198: did the fitted document encoders learn the sampled reversals?

Mechanism check only. No updates, new labels, model selection or tuning.
Use the locked L1.197 checkpoints, schedules, FIT keys and predictions.
Replay standard and robust. Pilot the complement of block 1 on TRAIN.
Require deterministic replay, matching schedules, fold isolation, FP16
support, original held W/P and link means. No other panels.

Take each distinct ordered four-key reversal in the sampled schedule
once per fitted model (not per repetition). Use the same document
packing policy as inference. Compare final versus zero on these rows.
Compare with the corresponding out-of-fold (OOF) model's change versus
its own zero on the *same* rows. Average repeated changes for each
unique row before component then link averaging. Each OOF model is
scored once per unique row. Report the coverage of the matched panel.
Also compute OOF changes over all FIT reversals once. For every view,
report full and excluding rows from block zero. Exclude by row origin,
not by the complement's name. Match cases, not baseline predictions:
fold calibration and other training cases differ. This is not a causal
estimate of memorization, or a new evaluation sample.

For two oriented margins m1, m2 (opposite correct goods), use
C=(m1+m2)/2 and B=(m1-m2)/2. Joint success W iff C>|B|,
net P = W - 1[C<-|B|]. Cross the new C with the old B, then the
old C with the new B. Keep original margins for actual endpoints;
use extended precision and verify exact sign reconstruction for
crossed endpoints too. Report movements of C and |B| divided by
the model's TRAIN temperature, actual W/P and both crossed W/P.
Report the fitted surrogate change (robust mask only for robust),
on the same distinct rows. Crossed views are not deployable.

Require positive count-weighted and link-weighted changes on *both*
W and P in full and outside views. A positive TRAIN contrast change
alone cannot justify an offset fix. Only investigate cancellation
if contrast-only gains pass on sampled TRAIN, corresponding OOF and
all OOF, while actual OOF fails. Otherwise distinguish weak fit from
poor transfer. Do not revive or retune either checkpoint.
