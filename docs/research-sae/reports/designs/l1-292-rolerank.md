# L1.292: can the prefix residual predict a better order?

One offline transfer test conditional on L1.291 availability,
using only the fixed TRAIN queries. No reranking, US FIT, L1.22
or tuning. This is not a single-forward encoder result. All
variants have identical access to four frozen passes, retain
the same Q64 slots, caps, mass and FP16 as L1.289; unchanged is
a zero-cost reference, not an equal-movement control.

Replay L1.289 first-moment training on the source human axes,
equal active halves. Do not recalibrate the seven features.
For each of DD, DQ and QD use the L1.291 residual divided by
the RMS of its own centered before-projection view; constant
views use zero. Fit one coefficient by ridge (.01) to the
remaining label residual. The joint and sequential fits agree
because of per-query orthogonality. Fit a placebo using DD
with its 64 entries permuted by an ID-seeded shuffle of the
sorted slots, independent of teacher, market and batch order.
Hold the seven coefficients fixed for this placebo too.
Check single-row policy and unchanged first-moment step replay.

Lock both models before scoring. 32 then 2048 lists and all
314 ES / 404 JP opposing episodes. Compare the predesignated
DD arm vs unchanged seven-feature fit, QD mask, DQ prefix,
permuted DD, raw, reflected raw, base, reverse DD and fair.
Apply all L1.289 rank gates. If a control ties DD, the test
cannot establish incremental value. Count exact action changes,
dual repairs and losses and changes in predictions on ordinary
lists; do not select an alternative winner on these data.
