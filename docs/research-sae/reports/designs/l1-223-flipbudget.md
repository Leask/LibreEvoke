# L1.223: finite direction exposure on source TRAIN

The same 314 ES and 404 JP development episodes as L1.217 are
considered separately as training sources. No cross-market scoring,
new outcomes, private-label optimization or evaluation-family access.
This is a supervision inventory, not evidence of generalization.

Use exactly the original strength, frequency and raw coactivation
ranks, leaving both queries of the episode out of the reference bank.
No further feature variants. Pilot 32 episodes using the full bank;
reproduce those rows in the full inventory. Use all 13 antipodal
pairs of nonzero ternary triples, unit-normalized, oriented with the
first nonzero entry positive. No search over weights. Both signs
use the production research allocator (fixed support, FP16 movement,
same mass). Repeat with the opposite tie order: the negative of the
other sign's move. Compare actions with the single-query allocator.

For W (strict dual win) and P (win minus double loss), compare
positive to negative direction within each episode. Stable vote =
both tie orders yield the same nonzero sign. Report unique exposed
episodes, counts of episode-direction votes, changed votes under
tie reversal, and the concentration equivalent (sum c)^2/sum c^2
for each episode's count c. This is not a statistical sample size.
Check how often the stable direction agrees with the sum of signed
margins and the weaker side on the actual grid, and the initial
continuous margin-sum slope. Count exact ties separately.
Keep the number of episodes with *any* W/P variation over the 26
actions separate from the number with antipodal supervision.

Only test a direct finite readout for a target if both markets have
at least 32 stable episodes and concentration equivalent >= 32 each,
the earlier pilot-size floor, not a power claim. If both pass,
prioritize P (odd under full label reversal) and retain W for
comparison. If neither passes, check a bounded continuous target
based on the achievable margin range, not more probes or sweeps.
Freeze the rule before testing a student. Keep all old controls.
