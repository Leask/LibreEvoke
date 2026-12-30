# L1.163: separate local discrimination from cross-group transfer

Use only historical FIT. Check the L1.31 dual receipt, shard IDs and
digests, 3,066 WeMM double wins, 16,860 correct individual sides,
and exact L1.162 sparse alignment up to 1e-10 in each training
complement. Do not call a teacher model or build new predictions
on independent panels. Pilot complement 1 must replay.

Repeat the normalized contrast arm only. Unit-normalize each query,
then normalize its difference to the other intent. Use the mean
oriented unit product differences as before. The Q64/D384 and WeMM
4096-dimensional features have no shared coordinates. Cross their
two *Gram matrices*, never their coordinates, yielding four alignments:
SS, SD, DS, DD (query first). Reuse identical 511 group sign flips
and leave-one-group-out deletions in each cell. Test paired changes
DS-SS, SD-SS, DD-SS, DD-SD, DD-DS. Require positive, above the one-sided
95th percentile and positive after each deletion in every complement.

In each native space only, measure the *direct* inner product of
each query contrast with its own mean document direction. Use equal
mass per linked group, then per distinct query pair, with the same
signs, deletion and criteria. This statistic is unavailable to a
student at query time. Positive local alignment can coexist with
near-zero off-group agreement. It does not imply two strict wins.

Only prioritize a single-endpoint replacement hypothesis if the
hybrid cell and its paired advantage over SS pass. If DD passes
but neither hybrid passes, inspect dependence on a shared coordinate
system. If no cell passes but native local direction is reliable,
stop using global pair transfer as a teacher: analyze which local
evidence is suppressed or offset before training again. These are
different encoders, not a controlled test of SAE compression alone.
No re-ranking at inference or change to release code.
