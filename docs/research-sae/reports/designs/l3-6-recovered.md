# L3.6r: independent verification of a split stream

Prelocked 2026-12-29 UTC before suffix inference, inspection of final outcomes
or implementation. [Original acceptance](l3-6-acceptance.md), [recovery
contract](l3-3-recovery.md) and [independent preflight](l3-6-preflight.md)
remain binding. CPU only, no producer changes, no false legacy success,
no synthetic terminal on Rio, no access to real topics, judgments or ranks.
This layer is necessary but not sufficient for any later access.

Hypothesis: an independent reader can reproduce one logical ordered stream
from three immutable physical owners without copying shards, rewriting old
receipts or weakening either historical witness domain. Before considering
live evidence, require synthetic equivalence to uninterrupted replay through
the original CSR-to-index materializer including a short tail, exact mass,
tile, duplicate and local alias checks, and refusal of the old two-owner
interface on the interrupted layout.

Pin the real new launch as observed: package
`c2cf839f88d4296c5e165d42ee3e4bc0105e713449115f2ad82b14a22e769218`,
worker lock
`84b184596feb272abb5c5eee3cf386ed0637993f9681a0026e5ac5b3bed320c5`,
outer 16571, supervisor 16641, worker 16661, CPU 3. Require both actual
completion pins, exact canonical outside wait bound to the supervisor
and exit hash, all stopped/failure checks, package lineage, partial pins,
full counters, cumulative time and hard resource caps. Preserve the two
legacy parsed-prefix and six digest-array checks in addition to the last
755 and 759 extension witnesses. Independently read the position, length,
SHA and manifest of every payload. Require the same 1,280-prior document
projection as the CPU preflight and preserve both cross-shard drift counters.
A nonzero count must not pass admission even when the worker exited cleanly.

Reject wrong source, missing or extra output, overlap, renamed or linked
files, prefix substitution, counterfeit terminal for te3301, suffix-only
or incorrect counts, missing or changed supervisor/wait, altered payload
and changed lineage after replay. No change to L3.6 tx/ty budget or access.
Before a live approval, separately version the restricted runner and
query consumer paths, rebind launch pins, require release of both locks,
and acquire fresh independent evidence. The current run is not a test
fixture. Until those gates pass, do not start tx, ty or query access.
