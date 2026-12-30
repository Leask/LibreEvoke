# L1.303: are the same comparisons harmed across source refits?

Fixed L1.301 residual and all 128 L1.302 residual refits; no picking,
no new labels. First 16 and then all paired TRAIN episodes per site.
Recompute every action and signed margin from query features, frozen
coefficients, original postings and L1.293 lexical margins. Require
exact replay of every L1.302 episode total. No validation panel.

Count private correct-to-noncorrect events (loss), the converse
(repair), and recurrence over refits at fixed episode, query side,
comparison and lexical cell. Report the fraction of gross losses on
cells harmed in >=96/128 refits. Also count unique comparisons
ignoring cells. Never use settings as independent trials.

Diagnose abstention for the original student, not a deployable gate:
allow the move or no move per query across ALL lexical cells. Veto a
move that loses any originally correct private comparison, then
prefer a nonnegative main margin shift. This is an exact upper bound
on dual wins and net under strict protection: one score increment
serves every lexical setting, and both metrics are monotone in both
margins. Retain neutral shifts only if safe. Compare also the same
oracle without the protection constraint. Veto uses labels.

Separately measure reference action stability as one minus mean L1
discrepancy to its refits divided by twice its movement. No labels or
target product needed for that score. Report weighted probability
that a side capable of a safe new dual win under the oracle (base
side not correct in that cell) has higher stability than a side with
a private loss under the reference, half credit for ties. Require
>=5 average safely recoverable new dual wins in EACH market and
probability >=.60 on each to pursue a stability gate. This is a
necessary supply/ordering screen on reused TRAIN only. If the safe
ceiling fails, change the action rather than tuning a stop rule.
