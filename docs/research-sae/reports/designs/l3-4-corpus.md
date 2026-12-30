# L3.4l: restore the accepted document pair for the TRAIN readout

Locked 2026-12-29 UTC after a disposable mapping reproduction, before
implementation. [L3.6c](l3-6-runner.md) authenticates documents, not query
access. [The ledger](l3-4-ledgers.md) accepts in-memory objects. Do not
change either frozen interface or the comparison, create a scoring permit,
or run a real job here.

## Falsifiable integration claim

An accepted replay can be restored without any model, tokenization, raw
corpus, mixed FIT archive, new persisted document copy or label access.
The exact restored objects, not caller substitutions, can feed the existing
frozen plan and column writer. A different source with identical DF must
not qualify. In a synthetic cache a read-only mapping observed a TF change
from 1 to 7 while DF stayed fixed. Test both score stability of the private
snapshot and rejection of a changed producer at end of consumption.

## Admission and checks

- A separate outer parent observes each tx and ty wait. Require independently
  retained receipts, exits, projection, wait and audit pins, the frozen
  L3.6c package and chronological producer/tx/ty success. Drift is not a
  pass. The verifier operates in document-custodian scope; only it rechecks
  the document-only projection. It never opens the mixed archives.
- In PID order, read block zero only from td3301. Authenticate every other
  manifest and payload from te3301, including the tail. Preserve aliases.
  Match the full recovered tile audit including impact bits, not just DF.
- Then bind tf3001 to the collection hash and PID order. Decode authenticated
  NPY v1 bytes into a read-only CSC snapshot (no live mapping, no CSR).
  Verify canonical rows, lengths, empty bags, counts and key identity.
  A file stamp change during consumption vetoes return; stamps never
  substitute for content hashes. Recheck terminals at EOF.
- Keep the caller's stop, memory and two-lock guard through the whole
  operation. Test stale pins, wait failure, malformed shards, same-DF
  substitutions, drift, loss of guard and late mutation on synthetic inputs.
  Return nothing on failure. No passing claim for full-size memory, elapsed
  time or production throughput from fixture tests or payload arithmetic.
  Full scoring still requires its own bounded, separately reviewed runner.
