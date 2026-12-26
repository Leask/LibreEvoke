# L1.10b: test the scale shortcut, exploratory follow-up

The first FIT audit showed almost identical net changes and near-floor query
impacts. New-to-L1.9 ESCI and WANDS are already exposed. Do not rerun selection,
claim an independent confirmation, or retrospectively change L1.10's decision.

1. No training: on every panel replace both sides with native weights times
   0.75 rounded to FP16. Compare to G. Also directly raise the lexical
   coefficient by 1 / 0.75^2 with native weights. No rank fusion.
2. Same seeds, steps, data, masks, scale and learning rate as L1.10. B is
   the uncentered hinge anchor. C keeps B loss and preserves each vector's
   mass before quantization: multiply by 1 + (tanh(logit) - its impact-weighted
   mean) / 8. P keeps the original uncentered multiplier with a soft inversion
   probability sigmoid(-gap) in FIT units; M combines both interventions.
   J and K use M with G/S teacher weighting. Keep all checkpoints.
3. Check pre- and post-rounding drift. Score all new heads on the new ESCI
   subcatalog and WANDS only. Evaluate the constant controls on original ESCI
   as well. Compare per-query mean metrics and paired bootstrap intervals.
   Do not claim success based on a contrast with native alone; the shortcut and
   teacher-shuffle controls matter. No production or package changes.
