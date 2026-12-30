# L3.13: equal document input, unequal posting?

2026-12-29 UTC. Before observing weights, lock this **local** falsification
test. [L2.75](../l2-75-projection.zh.md) concerns queries, not documents.
[L3.3](l3-3-corpus.md) removes new duplicates only inside each shard.
Does an unchanged marked input imply a byte-identical D192 across batches?
This matters to [ty](../l3-6-runner.zh.md), **not** model selection.

- Offline CPU only. Pinned student, tokenizer, separately pinned source,
  eval SDPA, TF32 off, seed 31011, one thread. Use the actual document
  batch and CSR packer. CPU does not execute the CUDA head autocast.
  No Rio code, T2 artifacts, labels, searches, or re-encoding corpus rows.
- Eight distinct sequences, prefixes of authored repeating prose, alternating
  English/Chinese, content lengths 11, 27, 58, 119, 377, 461, 506, 509.
  Keep ordered row identity by full marked bytes, not output equality.
  Control: change only the part *after* content token 509 on row eight.
  The two positions must survive, with one forward row and identical codes.
- Reference: all eight in order, including the extra tail alias in the
  shard. Repeat, reverse the eight unique inputs (same geometry, different
  positions across the 2048-token head boundary), and encode singleton rows.
  Also compare the four short inputs together against the same four with
  only extra right padding to 512 (diagnostic hook, not a native batch);
  compare the latter with the full native batch prefix. Never attribute
  the full-versus-short difference to padding alone.
- Compare active backbone, FP16-transferred head inputs, rounded pool and
  final positive postings separately. Split support from amplitude drift
  like Replay; verify every contrast with that implementation. Repetition
  drift or alias failure means investigate controls, not a shape claim.
  Any unequal native posting falsifies unconditional invariance on this
  backend only. Zero changes cannot certify other inputs or CUDA.
- Report the sharp score radius over nonnegative vectors of support at
  most 64 and L2 norm at most one: larger norm of the largest 64 entries
  on either side of the signed document difference. Check with explicit
  witnesses and small exhaustive tests. This is not a query, ranking,
  fused-score or quality estimate. No threshold is excused by small error.
- Leave the frozen package and drift veto unchanged. No alias collapsing,
  filtering, model change, replacement or new launch. A real drift finding
  still requires independent review of the original terminal and evidence.

## Follow-up locked after the initial CPU result, before any eight-wide test

The initial short padding arm had one amplitude-only change. That arm
used four rows. A more realistic contrast should not infer a corpus
problem from the singletons or from the artificially padded call.

- Fix seven rows: the first four plus new prefixes of lengths 72, 93 and
  113. All eight rows use the same native packed forward, in one head
  chunk, and all compared slots keep their positions.
- Row eight completes four batches: English or Chinese, 119 or 509
  content tokens. Use offset one for every tail: offset zero would
  duplicate row four in the short Chinese case and defeat the fixed
  batch size (caught before running). Compare the first seven for both same-width language
  changes and both cross-width changes. Use the identical seven plus
  the short English tail with diagnostic right padding as an explicit
  mediation control. No other shape or text search.
- Change of the same rows only across widths with stable same-width
  controls is evidence of sensitivity to padding shape on this CPU.
  The forced and native long batches must agree at all taps on those
  rows before attributing the effect to padding alone here.
  Count actual touched keys, maximum absolute and relative changes,
  and whether the same D192 differences appear. Archive both outcomes;
  do not treat additional contrasts as independent samples.

## Cache intervention after the width result

A consequence, **not** a fresh estimate of prevalence. Keep a single
nine-position shard fixed. Use the seven shared documents, English long
at slot eight and English short at slot nine. Run the actual packer
without taps. Save the original long D192 in memory, not on disk, and
make it the only hit on a second pass. Every document is unchanged.
Check ordered input identity, packed CSR, exact reuse, pending order,
the short control cache hit (slot nine only) and per-position changes.
The predicted witness is a changed fourth document when slot eight
hits, despite it never being cached. Do not assume slot nine itself is
invariant. Report all differences. No actual corpus or cache changes.
