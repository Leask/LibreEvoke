# L3.4c: signed dense controls, without a score file or a second pass

2026-12-29 UTC. [Primary lock](l3-4-paired.md) · [Shared grades](l3-0-graded.md) ·
[WeMM prefix identity](l3-5-inventory.md) · [Sparse implementation](l3-4-readout.md).
Synthetic engineering check on Ann only. No retrieval panel access, credentials,
real teacher, inference, remote job, additional candidate or new calibration data.

## Binding

The future caller must authenticate query order, ordinals, features, mappings,
lexical cache and both dense sources before scoring. Require matching topic
witnesses for grading and scoring, identical PID-order witnesses for the
lexical, dense and judgment inputs, and explicit coverage of consecutive
unique-slot vector blocks. Keep integer slot and first-position witnesses;
aliases must follow the representative. Reject invalid shapes, nonfinite or
non-unit (absolute norm error > 1e-5) FP32 encoder rows. Do not deduplicate
distinct source positions for ranking or judgment. The disk producer and
custody chain still require a separate lock and acceptance.

Derive beta from exactly 256 x 5 already-exposed FIT scores, no labels or
other families. Use centered per-query sums of squares, accumulated with
the [existing coefficient rule](../../../../scripts/l2_reference_metrics.py).
Return the input digests, energies and scalar. Fail on invalid signs of raw
BM25, out-of-range dense values or zero energy. Calibration rows have to
be bound upstream to five exact source documents per query and never come
from development. The real persisted coefficient must be independently
verified and frozen before scoring. This check does not authorize its use.

## Algorithm

1. Accept consecutive blocks of up to 512 unique document embeddings. Fuse
   16 blocks into at most 8,192 unique slots on the scoring side. Compute
   FP64 dot products on normalized FP32 values with one numerical thread.
   Use fixed 128-question batches for throughput. No TF32 or FP16 dot,
   no quantization, score clipping, top-k before fusion or eligibility mask.
   Pin tile shape and math runtime for actual reuse; do not claim that
   different BLAS kernels have interchangeable rounding. Aliases reuse the
   computed FP64 **score**, not a fresh dot under another shape.
2. For consecutive slots [a,b), score positions [first[a],first[b]), ending
   at N on the last tile. A repeated slot either lies in this tile or was
   scored earlier. Retain earlier scores only for the distinct slots that
   recur across tiles. The number of those slots is at most N minus U.
   Keep the 1,000 highest signed scores per query per arm plus the number
   of additional ties, all judged scores and document eligibility. Reuse
   the graded reader and spill logic; include negative and zero scores.
3. Use the raw BM25 channel B on **each original position**, unscaled in
   ascending column order as in the sparse raw control. For the secondary
   dense arm compute D + beta * B once, not a rescaled per-term recurrence
   and not the sparse hybrid. Retain full lexical visits independently of
   the dense arms' paired ledger (whose posting work must remain absent).
   Reconstruct metrics, decompositions and tie group sizes at 10/50/100/1000.

## Rejection tests

Use a simple scalar or independently expanded FP64 reference and the
existing full lexical and graded evaluators. Compare all positions and
reported fields, not just nDCG. Require bit equality on binary-exact
fixtures, signed ties, aliases, and lexical accumulation. On non-dyadic
random matrices require maximum absolute dot error <= 1e-12 against
accurate scalar accumulation, exact evaluated metrics and tie counts on
separated scores. Any threshold discrepancy fails the fixture. Test
incomplete, extra, out-of-order and corrupted blocks, mutated topic and
PID order, future aliases, no lexical hit, no useful labels, all negative
or all zero, very large and moving ties crossing tiles, and different
lexical scores on the same neural prefix. Reproduce the independent
analytic calibration coefficient and reject extra endpoints.

One single-threaded synthetic rehearsal in each geometry:
- small query set with all 2,303,643 positions, 2,301,297 slots and a
  small vector width; verify all results against independent expansion;
- the real 4,096 dimensions with a short final block, at least 129
  queries and one full tile, plus a cross-tile alias;
- all 3,297 query rows and a reduced width and depth for reducer sizing.
No full-size rectangular score persistence. Stop at 120 wall seconds or
3 GiB process peak. Report workload, peak and parity, never infer a live
speed, quality score or clearance from synthetic runs.
