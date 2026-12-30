# L3.4n: sealed, text-free signed scoring

2026-12-29 UTC. After reproducing a handoff problem in a disposable
fixture, before implementing the intake. No private data or launch.
[L3.4l](l3-4-corpus.md) explicitly delegated signed source identity to
the caller. A pair of caller-supplied vectors and checksums is not enough:
both negating vectors and reassigning one late alias, each accompanied by
matching local hashes, independently changed 4 of 94 column streams
accepted on the unchanged synthetic plan. This is not evidence of tampering.

After separate document acceptance, a custodian must have verified all
terminals and external waits and completed [the FIT seal](l3-4-coefficient.md).
Test handing only the following to the scoring side: immutable slot and first
ordinal bytes, the approved seal summary, and an exact ordered allowlist of
NPY paths, physical hashes and raw FP32 window hashes. Commit their identity
and previous approvals into the parent field **before** freezing the scoring
plan. Verify seal and parent independently. No source text, offsets, input
keys, FIT selection, per-document token lengths, or sidecars on the reader
side. Never accept an arbitrary stream from the caller of this interface.

Reconstruct the three original leading microbatches in one logical 512
slot block; do not re-encode. Revalidate each observed file, shape, exact
slot order and concatenated logical block against the accepted summary.
Require complete EOF and a final external guard before releasing the
columns. Preserve the corpus calculation and all frozen formulas.

Generated tests under the same 3 GiB / 120 s per process rule: matching
the original authorized reader on unequal block sizes, aliases and tail,
then hiding the raw source and sidecars; reject self-consistent mapping or
vector changes under the old plan, incomplete coverage, wrong ownership,
physical substitution, logical mismatch, early return or late veto. Require
integration with both role readers, not just header checks. This boundary
does not replace process separation, launch, resource or release approval.
