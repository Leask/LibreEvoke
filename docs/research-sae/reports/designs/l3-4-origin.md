# L3.4s: Does the contextual witness survive the token gate?

2026-12-29 UTC. Scope fixed before the first model call. Mechanism only.
Do not change the L3.1 extraction, the L3.4 readout, the 47 systems or the
order of corpus work. No FIT examples, role material, new labels or GPU.
This is not a new arm. See [L3.4r](../l3-4-student.zh.md).

## One distinction with two possible failures

A retained atom may take its largest ungated logit on a token that did not
emit it. If so, that token can still be useful context. We ask separately
whether this happens, whether the atom distinguishes two documents, and
whether changing its context alone measurably changes a frozen readout.
A positive answer does not justify switching a trained head at inference.

Use only the eight authored triples in [the existing probe](../../../../scripts/l3_coupled_probe.py).
Keep the given pair order, without interpreting it as a label. First use
the original questions, then concatenate the question two places later
(cyclic, one separating space, same language) to stress token competition.
The second panel is not an independent sample. Encode each role in original
order, batches of eight, CPU, exact pinned mSlideOn files and reference
source, same role tags, no truncation. Encode documents only once. Feed only
the accepted tc3101 parameter packet to the original verifier. No search,
tuning, data access by role, teacher calls or model choice.

## Checks before interpretation

- Trace the actual per-token top-32 indices inside the head call. A trace
  must match the exact tensor, values and the top-k constraint, including
  ambiguous cutoff ties. Do not substitute an after-the-fact sort. Require
  exact reconstruction after positive gate, max pooling and FP16 rounding,
  and compare features with the unmodified batch extractor. Fail closed.
- Among positive Q64 entries distinguish a missing original first maximum
  from a strictly smaller winning logit. Isolate exact ties. Count affected
  keys, mass, contexts, token distances in representation space and both
  direct and centered pair leverage. Use Q64/D192 raw dot units throughout.
  Include both panels and all 42 learned heads, not a selected maximum.
- For pair posting difference d, weight w and weighted mean b of d, measure
  the matrix G = sum_i w_i (d_i - b) e_i (h_emit_i - h_raw_i)^T.
  Its Frobenius inner product with W must match the actual change in raw
  pair margin under the two original centered project() calls (absolute
  tolerance 1e-8). The largest possible absolute change under ||W||op
  <= 0.25 is 0.25 times the nuclear norm of G. This is pair-specific and
  cannot be counted as recovered ranking. No lexical mixing or rescaling.
- Report nonzero effects above 1e-8, sign crossings, and effect relative
  to the existing head's correction in aggregate absolute units.
  Synthetic controls: masked maximum, ties at cutoff, unchanged origin,
  non-intersecting but centered influence, common-mode cancellation and
  damaged evidence. Run an independent process repeat; compare all outputs
  excluding timings and process metadata.

If the source never differs, or all margin changes are zero on the original
panel, record that as such. A nonzero result establishes possibility only.
In neither case spend another GPU pass or use these examples to decide a
model. Revisit on TRAIN only after a real transfer failure and a separate
lock; the current corpus run takes priority.
