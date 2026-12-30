# L3.5e: bound the first real continuation, not a four-day guess

2026-12-29 UTC. Before extracting the completed timing series or running
any new teacher experiment. Some historical absolute timings and the
old total were already public, so the backtest is descriptive only.
[Batch screen](l3-5-batching.md) · [Pilot](l3-5-pilot.md) ·
[Continuation order](l3-5-continuation.md).

## Decision

Can pooled encoding time alone determine a safe wall limit? No if
startup, repeated custody, writes and sealing cannot be separated.
Keep the exact character reference, its 16 deterministic windows,
one-bit veto and original 1.35 multiplier. No speed switch, extra
forward, GPU allocation, change to the staged package, accessing queries
or opening a real evaluation. An estimate is not an admission ticket.

1. Recheck the SHA-bound L2.88 document producer's *aggregate timing
   fields only*. Use strictly consecutive, full 8,192-row intervals
   in each uninterrupted run separately, endpoints divisible by 8,192.
   Do not interpolate through the restart, include setup or the tail.
   Predict the next interval by (a) the previous interval or (b) the
   running mean of completed intervals in that run. Compare absolute
   percentage error and count of actual times exceeding 1.35 times each
   forecast. Report all eligible points; if either misses, explicitly
   reject the multiplier as an empirical envelope even on that stream.
   No inference from Bengali to Chinese. Do not retrospectively select
   any multiplier. Also report dispersion of the published e3001 padded
   counts as a PID workload observation, not timing or slot coverage.
2. For the future Chinese pilot use existing independent custody and
   admission before analysis. Require consistent nested elapsed times,
   all 16 reference rows and their actual positions. Separate character
   compute, optional challenger, pilot-window residual, other worker time,
   CPU and supervisor time. Do not label either residual as pure I/O or
   pure startup. Report the time range, token maxima, order diagnostics
   and per-segment overhead sensitivity, not a random-sample interval.
3. Account for exact missing slots, short batches, windows, vector bytes,
   two local verification reads, seal read including retained pilot, and
   three synchronizations per newly written window. Report logical lower
   bounds, not physical I/O forecasts. Count another pilot-vector read
   per open_reference call separately. Require room for all remaining
   payload above 16 GiB free *before* metadata or scratch. Insufficient
   space fails feasibility; passing this lower bound does not grant a run.
4. Before committing the full allocation, propose only the first disjoint
   8,192 uncovered slots, stopping on the existing window boundaries.
   Preserve these as the first reusable continuation. Compare their
   measured steady reference seconds per slot to 1.35 times the pilot.
   Also require separate startup, per-window residual, wall, allocations,
   peak reserved, available VRAM, CPU, RSS, free memory/disk, terminal
   and external audit evidence. If slow, incomplete or under pressure,
   review and do not automatically extend. Measure final audit costs
   separately. No extrapolation can grant a future segment.
5. Exercise a complete synthetic custody chain with a numerically vetoed
   challenger, a successful challenger and malformed data, and verify
   exact byte counts on a small corpus. Compare against independently
   computed totals on the full published shape. No dummy time or label
   substituted for real evidence. Fail on any accounting mismatch.
