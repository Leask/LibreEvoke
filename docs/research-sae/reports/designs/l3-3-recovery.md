# L3.3r: recover an interrupted producer, not a successful terminal

2026-12-29 UTC, before implementation and execution. Keep the original
[corpus contract](l3-3-corpus.md), all historical digests, drift veto,
independent CPU replay, resource ceilings and evaluation restrictions.
No rerun of an encoded document block, no model selection or training,
no query/role/grade decoding, no publication. Do not touch frozen packages.

## Boundary

[Post-boot evidence](../l3-3-interrupted.json) SHA-256
`68cb210055c24111a2c08744bbcf41035a5d0174e81e9285b73a5882f0772625`.
Hypothesis: identity of the source, code, tokenizer, each prior input and
the exact stored bytes can be established without issuing a second inference
for any completed block. Only the pilot is a success. Never reconstruct an
exit, elapsed time, peak GPU use or successful receipt for te3301. Blocks
756..759 have only post-boot sidecar pins, not pre-interruption witnesses.

* td3301 owns block 0; interrupted te3301 owns blocks 1..759 inclusive.
  Validate complete inventories, original lock, package, parent packages,
  log, absence of terminals/failure/stops and all 760 sidecars. Authenticate
  every NPZ and structural invariant, recompute every token digest, reuse,
  intra-block aliases and prior D192 bytes in a single ordered CPU pass
  before CUDA. Require that inputs, order, counters and evidence agree.
  Record cross-block discrepancies; they veto independent admission, never
  silently collapse or rewrite duplicate positions. Do not carry a new
  cross-block inference cache. The previous 1,280 document bindings alone
  are reusable. Obtain them by the pinned input and first-feature hashes,
  consuming only the five document columns, not generic mixed JSON.
* te3302 alone may write blocks 760..1124, starting at zero-based row
  1,556,480, 365 shards, last 1,691 rows. Checksum, read back and fsync
  each new shard. Before sealing recheck all three inventories, sources
  and counts, 2,303,643 positions and restored prior bindings. Return
  complete ordered manifests and totals, separately identify the suffix
  and account for earlier work. Never reuse a failed output directory.
* Negative controls: changed or truncated evidence, wrong owner, new old
  terminal, overlap, gap, failed token replay, prior or alias disagreement,
  late drift, missed suffix, wrong launch or missing lock. Demonstrate
  no inference on the synthetic prefix and compare the complete recovered
  stream to uninterrupted inference. Reject a corrupt prefix before first
  inference. Require the old and new package tests without skips.

## Operation and downstream constraints

Charge 52,000 seconds for both prior jobs (pilot supervisor <81 seconds;
te3301 supervisor at 1798535800.724 through boot at 1798586931 <51,131).
Allow at most 75,600 seconds CPU and wall for the resumed producer including
CPU replay. Total <129,600 seconds. Retain >=16 GiB free RAM and disk,
<10 GiB RSS, <20 GiB peak CUDA, <3 GiB NPZ. Use one idle CPU at nice 15
and only idle Rio GPU0 under supply and GPU locks with inherited descriptors.
Require local md0 healthy, clock synchronized, no shutdown or manual stops,
and no contenders. Check ClearML before execution; offline receipts on
unavailability. Preserve real supervisor and external wait outcomes. Check
package, runtime and launch controls in isolation before starting.

Do not admit te3302 via old te3301 terminal logic. Require a versioned
three-owner reader, fresh pins, complete replay and new acceptance approval
before any downstream query or reference stage. Producer success alone does
not qualify the corpus or grant evaluator access.
