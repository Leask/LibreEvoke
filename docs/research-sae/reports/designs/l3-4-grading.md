# L3.4g: bind grading to the TRAIN sources before pairing

2026-12-29 UTC. [Roles](l3-1-first.md) · [Estimands](l3-4-paired.md) ·
[Trace](l3-4-trace.md) · [Query projection](l3-4-queries.md).
Locked after synthetic bug reproduction, before changes. No change in
questions, arms, seeds, thresholds, bootstrap definition or data access.

## A gate with no lift

Identical seed score multisets (1, 0, .2) and (.2, 1, 0) can produce a
positive lower bound if first subtracting per seed, then summing the
rounded differences. On the existing synthetic screen this passed with
a lower bound around 1.85e-17. Accumulate signed original operands for
each topic before dividing, including frozen and matched references.
Do not add an epsilon. Keep the original per-seed observations. Require
a failed gate and exact zero interval on this case, and preserve a real
one-ULP improvement. A positive nDCG cannot have zero judged coverage
at 10, though a useful hit at 11 can give nonzero Recall@100.

## Separate scoring custody

Only synthetic data on Ann now. A future authorized grading process,
separate from encoding, verifies raw ta3103 and f3001 receipts against
existing pins in addition to the launcher's terminal, calibration,
artifact and code checks. Never decode fit displays or third endpoints.
No query or document text projection. Accept only the TRAIN source,
ordered topic population, complete outer roots and original role draw.

- Recompute and check role lengths, root closure on all 258,042 queries
  and 2,303,643 document positions, and the reserved union (3,063 roots,
  32,668 topics). All fit and depth topics must be outer singletons.
  General has 2,048 rows, 1,814 roots, largest 233 and squared counts
  56,108 (2,048 squared divided by the frozen effective count). These
  are identity checks, not outcomes. Do not reselect or substitute.
- Resolve the 1,613,421-row judgment source by first QID appearance
  independently of the query projection. Decode PID and grade only for
  the sampled development rows. Resolve exact PID bytes in collection
  order, not vector slots, lexical order of PID strings, or text aliases.
  A PID can have different grades for different topics in the same root.
  No imputations, no fit labels and no expanding the sampled population
  with unselected members. Verify complete streams and original digests.
- Before reduction, bind roots and judgment pairs to topic order and
  compare the source to the reader traces, not just one arm to another.
  Reject a shared grade permutation and a root swap preserving counts.
  A downstream digest is only useful if externally pinned before use.
  Preserve zeros. Feed the unchanged clustered screen and trace analysis.
- Exercise the real geometry with generated data, including conflicting
  judgments on shared IDs, explicit zeros, grade one, noncontiguous IDs
  and poison in excluded fields. Compare to independently generated
  truth, not a self-roundtrip. Use one CPU thread, no model, no local
  raw persistence, 3 GiB RSS and 120 s per rehearsal. Larger real-data
  work, including grading or calibration, still needs a separate lock.
