# L3.5b: paired WeMM scheduling and numerical veto

2026-12-29 UTC. [Inventory](l3-5-inventory.md) ·
[earlier preprocessor screen](l3-0-teacher-capacity.md) ·
[retrieval lock](l3-4-paired.md). Before reading real first-occurrence
slots or using GPU. This is a measurement contract, not execution authority.

The prior token sort saves 10.28% of padded positions on the *PID*
sample, not a runtime measurement and not the slot stream. Reuse every
historic-schedule vector from this pilot in the eventual document cache.
Do not spend a second full-corpus run on a throughput choice.

- 16 windows of 512 first-occurrence slots from the locked midpoint
  rule. Predeclare these windows as the first jobs of the eventual
  schedule; keep original slot IDs and use exactly the same shard
  boundaries in any extension. No shuffling the corpus to form a pilot.
  Keep the historical 0:32, 32:256, 256:512, then 512-slot boundaries
  with the final short tail in the full stream. Pilot windows start
  strictly beyond the first 512. No overlapping windows or repeated jobs.
- Use the original local WeMM 9B loader (BF16 forward, SDPA, TF32 off,
  seed 27001, FP32 embeddings and normalization, four per batch).
  Use a synthetic warmup and the existing probe; measure only true
  document role. Require the exact historical loader, pins, environment,
  normalized() and tokenizer hashes before execution. No local model
  download. Preserve the full processor input, including boundary spaces.
- In each window use stable character sorting as the persisted reference.
  Alternate character-first and token-first to balance order. The
  challenger predicts lengths from tokenizer.json and the checked e3001
  render; include this cost inside its timing, without replacing the
  official processor. Independently verify against processor token IDs,
  masks and position shapes outside the timer before using token timings.
  Synchronize GPU at both boundaries. Include sorting, preprocessing,
  transfer, forward, unit normalization and original-order scatter.
  Exclude shared reads, verification, archival I/O and startup. Record
  timing, ordered permutation digest, slot, input and output fingerprints.
- Only the two control passes on these predefined windows may duplicate
  encoding. If any paired reference FP32 row differs by even one bit,
  stop token replays for all later windows. Record mismatch count, worst
  cosine and absolute drift. A failed reference, nonfinite result, GPU
  pressure or invalid mapping stops the whole producer; retain evidence.
  A numerically different challenger never replaces the reference.
  A passed pilot does **not** prove unseen rankings unchanged.
- Recommend a separate extension review of token ordering only on 16/16
  bit-exact windows, at least 12 strictly faster, a pooled elapsed saving
  of at least 5%, and nonnegative pooled savings in both order strata.
  Otherwise close the branch. Never extrapolate an early prefix timing.
  No adaptive re-selection of windows, revised threshold or padding proxy.
  The extension defaults to reference even on a positive screen.
- Report 1.35 times the pooled character time per document for remaining
  documents, excluding the 8,192 already checkpointed, plus independent
  startup, I/O and audit allowances. This is a planning estimate, not a
  budget, SLA, confidence interval, or reason to omit a baseline.

Single-threaded Ann tests use deterministic fake models only. Exercise
stable tie order, negative coordinates, exact restoration after scatter,
the short tail, a one-bit veto despite near-unit cosine, malformed
outputs, partial samples, biased timing order, uncharged work and
coverage mismatches. No new Rio work while the existing writer is live.
Before any execution, separately lock implementation and transport,
receipts, pilot admission, contention and memory/timeout controls.
