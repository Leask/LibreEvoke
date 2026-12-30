# L3.6e: read-only check of the original producer before the custodian

Locked 2026-12-29 UTC during te3301. Supplemental check, not a new
gate for model selection. Keep the [acceptance rules](l3-6-runner.md),
[launch contracts](l3-6-wait.md), both pinned packages and all thresholds.
The runtime metadata survey already happened; it is not a terminal check.

## Failure mode

The old producer can write done before the supervisor exits. An internally
consistent final manifest need not identify the same extension observed
during the run. The original terminal consumer checks two early prefixes
(40 and 76 parsed extension sidecars); later checkpoints observed *lists of
sidecar digests*, excluding the pilot. The receipt stream includes the pilot.
These hashes are not interchangeable. Freeze these independent witnesses:

    272 bfbaab80d42eb0e45261a6f51125befa00bda6c4d8071b72db64371be7ef498f
    442 45eebf4cf459abb40b830f9e06c9b5a56840c912e192ccf1603aeb04ecfb0367
    457 d2750e46116ba1714f385e9190292f00de6f29951fef47e623d2c5b5c8ea32eb
    459 67db94b01b8c4c39fff5e0a43c986b7aa58a20511f52c4845c5982168f9ca2ea
    467 e197c5655d95a2a0efec486d1e50404768ccde3040ed99e033638802a0404cab
    481 f9101af7b13719258fc83105ef6e6eb31f30459dd9f0ee7b8c9e868773600dda

## Test and use

- After actual exit, independently measure the old receipt and exit. Never
  choose a run or approve those measurements by listing a directory. Use
  a fresh staged tx36NN layout, the pinned helper and the frozen validators.
  Refuse an occupied lock, remaining producer PID (including ambiguous PID
  reuse), stop, failure, wrong runtime origin, package or terminal mismatch.
- Under the same two nonblocking locks, verify the manifest against the
  observations above. Stream the original bytes once, sequentially, with
  the original <3 GiB cap. Reconcile position counts, aliases, bytes and
  nnz. For each committed block with n nonempty rows and P postings,
  let m = 192n - P. At least max(0, n - m) and at most n - ceil(m/191)
  rows must be full. Verify the upper/lower interval can be read without
  inspecting any posting. For D96 at most 96n postings could remain;
  at least ceil(max(0, P - 96n)/96) rows would necessarily change.
  Apply the latter inequalities to the observed prefix only, without
  extrapolation, selection, tuning or pruning. Report no query utility.
  In the complete stream, independently repeated fresh encodings equal
  census duplicates minus shard-local aliases minus (reused - restored);
  not an estimate of numerical drift. Recheck the terminal evidence.
  No model, CUDA, projection, token
  replay, query, scores, launch, new wait, or persistent output.
- Test with an isolated synthetic producer, including a short final shard,
  a changed last byte, misplaced pilot, incorrect input pins, active PID,
  lock contention, cancellation and contradictory counters. A successful
  report only supports separate manual review for tx. Never waive the
  independent replay, drift veto or tracking/resource checks at launch.
