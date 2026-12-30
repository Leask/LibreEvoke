# L3.5a: exact first-occurrence WeMM document slots

2026-12-29 UTC. [Paired readout](l3-4-paired.md) ·
[teacher census](../l3-0-teacher-capacity.zh.md) ·
[source](../l3-0-text-evidence.zh.md) · [sparse stream](l3-3-corpus.md).
Lock before implementation. No topic access, no GPU, no change to the
running producer. This is a document inventory, not a ranking experiment.

## Hypothesis and source witnesses

We can avoid repeated document inputs while retaining all PID ranks, exact
per-document lexical scores and the same ordered population. The raw T2
collection is the only document source. Never call the broader source()
or collect() entry points here: they also touch questions, labels or roots.
Do not open old mixed panels, borrow vectors by ordinal, or transfer data
to the local checkout. Authenticate the existing public summary receipts
u3001 and e3001 by SHA256, not just the number of documents.

- Bind exact byte count, collection digest, pid/text header and ordered
  NUL-delimited PID digest, strictly increasing decimal IDs, no blank input.
  Compare all 2,303,643 positions, 569,512 clipped documents, 12,195
  trailing-space prefixes and 2,301,297 unique raw input strings against
  the two witnesses. Prefix: strip the decoded full field once, then take
  768 Unicode code points. No NFKC, lowercasing, second strip or tokenizer
  equivalence. The model's processor still owns its own template.
- Store position to slot, first position, byte offset of the first record,
  and exact prefix SHA256. Use first occurrence only. On digest matches
  require actual prefix equality before reuse; abort on collisions. No
  query data, raw strings or PIDs in the persisted mapping. Validate the
  mapping after fresh load including all fields, array schema, per-array
  checksums and all first occurrences. Replay against the independent
  original records reader and check offsets during actual shard reads.
  Never collapse positions for scoring. Apply lexical scores by original
  position, not vector slot. Any partial record or hash mismatch stops use.
- Eligible for reuse only under a separately locked, identical teacher
  contract, authenticated mapping and terminal. An incomplete GPU job
  must not be silently resumed or restarted. Any producer needs its own
  fresh preflight, writer locks, resource checks and private receipts.

## Tests and limits

Before real use, compare every mapping field to a plain string-keyed
reference on synthetic fixtures. Include supplementary Unicode, embedded
tabs, CRLF, clipping across code points, normalized lookalikes, delayed
aliases and clipping-only aliases, source/order mutations, forced digest
collision, matrix reordering, short final window and broken persistence.
Check that two aliased documents still get different hybrid scores.

A single synthetic, in-memory stress run on Ann with 2,303,643 positions
and exactly 2,346 aliases must preserve the independent source order,
slot count, every position and every extracted prefix. Include the first
and final partial batches. Single numerical thread; RSS below 2 GiB and
wall time under 180 s. Do not extrapolate timing to the 3.66 GB original
or count this as a measured model speedup. Keep only aggregate evidence.

For later paired GPU tests, identify 16 evenly dispersed 512-slot windows
on first-occurrence slots, not on the old PID count. Verify these are
disjoint and immutable under restart. No passage or topic selection by
difficulty. Compare the historical stable character ordering with stable
token ordering before changing any batch convention. This document alone
does not authorize a pilot.
