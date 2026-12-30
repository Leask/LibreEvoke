# L3.5h: count Dense checks between actual custody boundaries

2026-12-29 UTC. Pre-implementation hypotheses. Extend the accounting, not
the permissions, of [L3.5e](l3-5-cost.md) and [L3.5g](l3-5-successor.md).
The former counts two reads before a new window is returned and one final
seal; the latter adds external acceptance and checks on previous results.
Do not change any existing package, release a lock, weaken a digest, run
real teachers or score anything.

1. Reuse the synthetic L3.5g 17,267-position case with the original
   independent process, inherited locks, wait, pilot, 8,192-slot first
   segment and 881-slot tail. Wrap, do not replace, the checks. Count
   successful full mapping replays, rows, mapping restores and unique-key
   checks, actual vector-file reads (headers separately), and window
   input slots. Attribute to proposal, supervisor, worker, independent
   consumer and final seal. Exclude fixture construction. Count application
   reads, not disk traffic, timings, page faults or unobserved work.
2. Predict one full input replay and two mapping restores per proposal,
   worker and consumer, zero for supervisor and seal. Each of those three
   phases reads every pilot and first-segment vector once. New files are
   read twice by the worker, once by the consumer, then again during the
   seal. Compare the sealed output to the pre-existing signed synthetic
   hash. A wrong terminal pin must fail before input replay. Change only
   a PID on an alias row, keeping file length and all text unchanged;
   require rejection by the full replay before accepting pilot vectors.
   Restore the fixture and keep both negative controls out of totals.
3. Use only the already-pinned corpus metadata and real frozen window
   schedule for arithmetic. Report the two-segment incremental ledger and
   a separately labeled scenario if the same per-open cost were applied
   to all remaining segments of at most 8,192 new slots. Count physical
   windows, preserve 32+224+256, pilot holes and short tail. Include no
   repeat vector inference. Compare to one reference open per segment;
   do not assume replay of every prior vector or authorize a third run.
   On any discrepancy record the cause; do not extrapolate unverified
   counts. No interpolation from synthetic clock to Rio wall or GPU time.
