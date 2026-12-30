# L3.6c: two separately admitted CPU jobs, not a ranking release

Locked 2026-12-29 UTC while te3301 was active (no final pins yet). Extend
[document acceptance](l3-6-acceptance.md) and the [restricted projection](l3-6-projection.md).
The [previous audit](../l3-6-acceptance.json) supplies the TF exit, TF lock
and first 40 extension witnesses. Also bind the first 76 extension sidecars
to the following hash, observed before the final receipt.

    a79e2e4b8b03c1312d6d500f018e75c33a05d001dcf4df04efdabf5b55ff88ed

## Hypothesis and gate

An interrupted or mismatched handoff must not be usable even with a
plausible done file. After producer exit and independent review of the
te3301 receipt and supervisor exit hashes, use a fresh tx36NN custodian,
then a separate ty36NN replay. Supply that same pair of hashes to both.
The latter additionally requires the reviewed tx name, receipt, exit
and archive hashes as external arguments. Do not start the second job
automatically. Compare the full ordered manifest to both earlier prefixes
and verify TF lock and exit against independent pins before reading inputs.
A wrong prefix or missing terminal aborts even the custodian.

Both jobs use identical private packages, inherited nonblocking L2 GPU0
then L3 supply locks, no CUDA, one CPU at nice >=15, one writer, no
network downloads. Reuse the L3.3 environment with a private module cache.
Check stop files, supervisor ownership, code, disk and memory floors (16 GiB).
Review tracking separately if the existing ClearML endpoint is reachable.
No new run in an existing namespace. Verify code before admission, after
work and at consumption. Lock, done and log tails alone are insufficient.

- Projection: 300 CPU seconds, 420 wall seconds, 4 GiB peak. Only the
  custodian may use the three mixed artifacts under the restricted protocol.
  Persist one private sorted document archive, read it back and validate.
- Replay: 5,400 CPU seconds, 7,200 wall seconds, 12 GiB peak. For context,
  the [earlier census](../l3-0-f3001.json) took 4,250 CPU seconds with
  additional views. This is a cap, not a prediction. Replay only the
  document archive and approved document sources, never the mixed files.
  Check 2,303,643 positions, 2,424 duplicate excess, 1,280 restored keys,
  TF including 31 empty bags, and conservation of postings across DF bands.
- Keep nonzero inter-block support or amplitude drift as a completed
  diagnostic with mandatory review, not a pass. Test both branches and
  refusal of stale or rewritten evidence. Neither clean result nor
  successful child exit is a ranking, training or model-selection permit.

Preflight on synthetic data, including separate supervisor and child
processes, inherited lock contention, interrupted artifact, wrong external
hash and mutated code. Preserve failed attempts. No live deployment here.
