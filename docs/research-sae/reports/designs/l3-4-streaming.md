# L3.4h: shared document I/O without joint role batches

2026-12-29 UTC. Synthetic, local Ann only. [Signed readout](l3-4-signed.md),
[query order](l3-4-queries.md), [grading](l3-4-grading.md) and
[paired selection](l3-4-paired.md) remain mandatory. No real input, model,
artifact discovery, retrieval authorization, arm changes or Rio jobs.

## Can the two roles share a pass?

The existing scorer already consumes the vector stream once per call,
not once per query. A separate depth and general call would read it twice.
Pilot and extension documents are NPY, not compressed. Test a single
authenticated iterator over exactly the same logical blocks. Keep each
role's own 128-row FP64 dot schedule including its partial batch, alias
scores, frontiers, full judgment traces and topic order. Never concatenate
roles to form a mixed dot batch. Never pass fit into either role.
Check disjoint ordinals and shared document identities before reading;
enforce independent role pins in the grading process. One failed source
or incomplete EOF invalidates both outputs. Keep the independent single
reader available. One stream is acceptable only if the original ledgers,
score bytes on each role-local batch and tie counts match, two traversals
become one, and all existing checks still pass.

## Posting boundaries

The corpus is stored as canonical CSC, with potentially long int32
posting lists. Test whether searching a Python list of two native integers
repeatedly adds work proportional to the full column. Compare against
the same search with bounds in the posting index dtype. Use the frozen
synthetic high-DF fixture and identical 8,192 and 65,536 position
boundaries. Include explicit int64, small, empty and mixed-width tails.
Record peak traced allocation for just the two-bound lookup. Also run
alternating whole-query lexical passes using the actual arithmetic
(IDF, FP16 impact, FP64 accumulator) and the identical term order, one
untimed pair then five timed pairs. Compare digests and visits on all
runs. Adopt only if the 8,192-row median whole lexical time drops by at
least 10%, the larger tile median does not regress by over 5% and
all bytes and counts agree. Never infer a GPU, live, or retrieval model
speedup from this. No change to the frozen cache or training package.

## Stress tests

One numerical thread, in-memory generated vectors, no score file; under
120 s and 3 GiB peak per process. Exercise 2,301,297 slots with 2,346
aliases at small dimension; 4,096 dimensions with more than a batch
in both roles and a tile-crossing alias; the full 1,249 and 2,048 role
sizes at reduced shape. Include signed ties, same PID with different
judgments, different lexical scores on aliases, non-multiple tails,
source failures, and a trailing block. Compare both arms and all
result fields to independent calls, using SHA-256 on every score tile
or direct byte equality; do not rely on timing for I/O savings. Report
exact logical work separately from measured CPU and RSS. Real use will
require re-locking the consumer and a complete authenticated read.
