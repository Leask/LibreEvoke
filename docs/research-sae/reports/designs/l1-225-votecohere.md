# L1.225: how much of the apparent preference is self-agreement?

Use only L1.224 source TRAIN records. No new fitting, held-out
families or slate selection. The target is the 13-dimensional signed
net-vote row with total absolute weight one per exposed episode.

1. Score each row by signed agreement with predictions for all axes:
   sum y times predicted sign, averaged over exposed episodes. Report
   full-source fit, leave-that-episode's-votes-out, and opposite-source
   agreement. Repeat for the pooled, matched-exposure, signed grid and
   slope rules. Keep all non-exposed training rows in the predictor.
   Removing votes is not refitting bank statistics.
2. Give each axis its own free sign. Its in-sample ceiling is the sum
   of the absolute column sums divided by exposed episodes. Compare
   that upper bound with a leave-one-out majority. It is a bound on
   agreement with this vote table only, not W, P or all encoders.
   Also measure agreement within each episode using only its own
   3D vector; it is descriptive, not a transferable prediction.
3. For both free signs and the primary 3D net rule, calibrate fit
   and leave-one-out against 4096 independent whole-episode Rademacher
   flips per market (seeds 122501, 122502). Keep all within-episode
   dependence, abstain on ties within 1e-12. Pilot the first 128
   randomizations on the same table. No formal population inference.

Consider evidence of a shared three-dimensional net signal only
if both markets' primary leave-one-out scores are positive, above
the 95th reference percentile and transfer positively. If that fails
but both free signs pass the same checks, examine the readout
restriction. Otherwise do not enlarge the global vote model.
Investigate conditional evidence or training supply rather than
tweaking the 13 axes.
