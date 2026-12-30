# L3.4m: can one budget describe the exhaustive comparison?

Preflight lock, 2026-12-29 UTC. [Frozen readers](l3-4-paired.md),
[previous dimensions](../l3-4-streaming.zh.md),
[document memory](../l3-4-corpus.zh.md). No model choice, calibration,
changes to posting order, sorting, arithmetic, tie accounting or scoring
permissions. No access to real queries, grades, vectors, encoder or GPU.

## Decision

The reader's fixed output geometry does not fix its CPU time. Test whether
a constant per-question sparse ETA can miss by at least twofold between
controlled extremes with identical corpus, D192, Q64, head and term counts.
If so use actual DF work alongside completed topics for any future local
rate estimate. Do not use a constant from one toy query to reserve the job.
Use the paired middle case to distinguish lexical pressure. Only consider
a semantic kernel change if accumulation consumes over half of timed sparse
work at both middle and high overlap; do not change this frozen reader here.

Check if the two complete query panels and teacher width fit simultaneously
with full document tile, recurrent aliases and a real-width tail in a
3 GiB auxiliary envelope. Report native high water separately from exact
array bytes, total logical work, and omitted input/output storage. Do not
authorize a full job from this. Measure readout stages separately from
reduction; there is no reason to keep the document index for reduction.

## Prespecified exercises

Single numerical thread on Ann; generated data only, no persisted vectors.
Each process below must fit 120 wall seconds, 3 GiB RSS. Stop that case
and retain the failure if it exceeds budget or disagrees. Use fixed seed
34073. No interval or throughput claim about Rio or real data.

- Sparse: repeated D192 tiles with 2,303,643 positions, full 42 synthetic
  heads and three controls, 64 active query atoms. Uniform cyclic overlap
  of 1, 6 and 18 atoms per document. Four lexical lists with inverse
  densities 3/5/17/333 at 1 and 6, and 1/2/4/16 at 6 and 18. A workload
  bracket, not assumed empirical percentiles. Three timed queries per
  case on identical inputs after one tile warmup. Include trace and grading;
  time the unchanged block iterator separately. Require reproducibility,
  exact work counts and independent single-column replays for frozen,
  endpoints of the trained bank, SAE and BM25, comparing full score bytes
  and original metrics.
- Signed: together use 1,249 + 2,048 questions, 4,096 dimensions, two
  full 8,192-slot tiles plus the 7,537-slot tail and 2,346 late aliases.
  Preserve role-local 128-question batches, original reader and explicit
  EOF. Count all positions and visits. Use exact binary sign vectors with
  independent integer dot checks, including both first and last queries
  per role. Verify pure and fused metrics and ties on checked queries.
  Time per tile separately from setup and finalization. Report rendering
  these sample tiles, not encoding or reading the whole 35 GiB source.
- Provide an exact work calculator over authenticated role joins, semantic
  DF, lexical columns and signed layout. Test it against actual reader
  totals on generated data; reject changes to membership, plans, source
  or dimensions. It cannot authorize a job or authenticate its own parents.
  Do not confuse 45 logical sparse outcomes or 43 hybrid visits with the
  actual number of shared posting traversals.
