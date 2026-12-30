# L1.243: supply of first-step decisions

Use only the frozen L1.211 TRAIN roster as scored by L1.241 and L1.242.
No new training, panels or query encodings. The two observations for
one shared product pair are dependent. Count affected episodes as well
as individual sides. Do not count L1.202 examples again.

For each query, compare unchanged (0) to raw (1). Tabulate the change
in shared sign and whether it can change a dual win for either setting
of the other side. Cross these directions with observed private changes
(strict correctness on each of two distinct comparisons): gain only,
loss only, conflicting, no flip. Lack of a private flip is missing
evidence, not a negative example. Count dropped or gained strict
correctness rather than score increases. Report shared ties.

Give an oracle all combinations on queries with at least one private
flip, even conflicting; on all other queries use a single fixed default
(always unchanged, or always raw, separately). Maximize W and P over the
four joint actions per episode. No additional retention restriction in
this loose upper bound. If neither default permits five extra dual wins
over unchanged in both markets, retire strict private flip supervision
as a direct activation rule for this pair of actions. The result cannot
rule out training on continuous information or a new source.

For context, activate only on unopposed private gains, and separately
activate unless there is an unopposed private loss. Contrast with their
exact expectations under independent permutations within absolute L1
movement strata, using integer FP16 subnormal units. This preserves
activated counts and total movement exactly per stratum. Account for
sampling without replacement if both sides are in the same stratum.
Report exchangeable query counts; fixed strata cannot identify effects.
These policies see private judgments and cannot be deployed. A pass
requires a common policy beating matched W and P in each market,
at least five W above unchanged while preserving private correctness
in aggregate, plus the oracle screen. It only warrants a further study.

Replay 32 episodes per market before full scoring. Bind scores, raw
steps, checksums, derived masks, bounds and control calculations. Check
that unconstrained full-information bounds reproduce L1.242.
