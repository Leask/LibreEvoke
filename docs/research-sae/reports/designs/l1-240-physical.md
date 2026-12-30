# L1.240: a physical assignment without an oracle inner loop

No fitting. Replay all six L1.239 picks on TRAIN. From the raw movement,
move the single largest absolute increment fitting the selected vacant
slot to that slot, breaking ties by smallest source atom id. Preserve
the donor sign. Nothing else changes. Compare each actual assignment to
the raw step and a uniform target slot from its exact fit-count class.
The latter has the identical eligible donor set and picks the same donor.
Randomize slots independently per query and calculate expectations exactly.

Record actual shared dual wins W, dual losses L, P=W-L, private correct
and gross dual changes vs raw. Include unmodified weights and raw.
Do not pick a winning arm. For each query also calculate optimistic
shared upper bounds, allowing no relocation or one relocation:
* Same class as heaviest with deterministic donor.
* Every legal class, largest fitting donor as above.
* Every legal class and every fitting donor.
* Every donor, protecting each private comparison strictly correct
  under raw. This is a privileged ceiling, not training supervision.
For the last two also count the cases with legal loss or damage.
Maximizing each shared margin independently simultaneously maximizes W
and P. A positive increment for one position is not a net ranking gain.

Require five possible new dual wins vs raw in *each* market even with
private protection before considering a one-step rank learner: four
favorable discordances without any unfavorable outcomes would still
have conditional one-sided fair-sign probability 1/16. This is only
a minimal screen, not evidence of power. If impossible, stop that
learner. If the deterministic donor also fails the five-win screen
while protection passes, prioritize choosing both endpoints. Report
what is lost before considering a broader action. No post-hoc pooling.
Use 32 episodes per site first. Check exact full-run prefixes and
L1.235 raw metrics; no fresh panels or release changes.
