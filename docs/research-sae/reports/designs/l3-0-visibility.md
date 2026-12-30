# L3.0: distinguish missing text from a ranking failure

[Isolation prerequisite](l3-0-isolation.md) · [Corpus](../l3-0-text-evidence.zh.md)
· [Earlier truncation caveat](../l2-42a-teacher.zh.md) ·
[Dense scope](../l2-88a-reference.zh.md)

## Input contract checked 2026-12-28

These are paths relative to Ann LibreEvoke or Rio ~/Working/LibEvoke.
The corresponding local and Rio loader, student, screen and dense scripts
match. The teacher loader is in L1/text-v1/code, not L1/code or the
d8801 package. Verified the existing processor, tokenizer and configuration
blobs against the pinned files, not another weight load. No new inference.

- [Dense capture](../../../../scripts/l2_dense_capture.py#L58) uses the
  first 768 Unicode code points of stripped title, newline and body.
  [WeMM](../../../../scripts/l11_encode.py#L56) passes text to the processor
  without a role prefix. The existing 9B config has max_text_length null,
  max_tokens 32768 and stage3_hf511; the exported processor builds a message
  and checks the eventual token count (processing_wemm_embedding.py lines
  1883, 2083, 2117, 2316). The 1024 cap in its audio-specific processor
  is not the text-only contract. Do not claim full-context teacher scores.
- [Student](../../../../scripts/l2_sw_encode.py#L31) uses stripped input,
  truncates to 511 tokens **including** tokenizer specials and inserts
  the task marker at index one. Both prompts are empty, padding and
  truncation are on the right. [Tokenizer](../../../../scripts/l2_screen.py#L110)
  uses mask-token padding. Do not reuse the untruncated small-panel helper
  or confuse model capacity with this experiment's 512 limit.
- SHA-256: loader a52c7d4710691e9c4cf1920e79889d7d94a7d40e9c2517caca0885c1dc872b3c,
  pins ee36e27f5fca0f9601494109d606bd1f3a545961a9b398e235cc9e306bab60fb,
  teacher processor 974566a2ea2857004062d5070d0d7f8be96d01e54dd9f9f9e343a61e49368591,
  student tokenizer 33b6ce1724e107a3298219a322b4c963fcfcb9c8661bd1f30189bdd0d36c4669.
  Use the checked [teacher manifest](../../../../scripts/l11_pins.json)
  and [mSlideOn revision](../../../../scripts/l2_screen.py#L33).

## Next diagnostic, not a new model-selection panel

Question: does the current student input erase explicit strict preferences
or join groups the raw text tests kept apart? A character boundary is not
a token boundary. Equal normalized strings need not tokenize identically,
and distinct normalized strings may still collapse to the same input.

Only after i3001 validation. Use the same T²Ranking TRAIN topics and shared
collection, raw stripped text, no invented titles. No model weights,
embedding, retrieval, teacher scoring, training or held-out judgments.
Test the pinned student tokenizer on CPU, offline, single worker. Confirm
role tokens, special-token insertion, masks, right truncation, padding,
and per-item equality against an unmodified CPU replication of the actual
batched call. Include extreme lengths, multilingual punctuation, combining
marks and literal special tokens. Fail closed on unsupported encodings.
Check queries separately by role. Bind any output to i3001 row order,
source hashes, tokenizer revision and loader behavior. Never persist text.

On the same rows compare the student at its current setting with a control
that first clips the raw string to the teacher's 768 characters and then
applies the identical student tokenizer. This is a **control**, not a
WeMM tokenization. The actual teacher processor needs its own identity
check before any split used for distillation. Compare each student's
unpadded model inputs with and without truncation; do not equate length
with information, an offset with a reversible prefix, or a decoded string
with token identity. Use a digest as a lookup, verify nontrivial hits by
exact equality. Keep all earlier links; quantify the additional unions
before changing any partition. No post hoc removal of hard instances.

For unequal human grades on a single query, identical document inputs imply
identical semantic scores under any deterministic shared document encoder.
At fixed lexical scores and fusion the final order of these two items is
therefore determined by the lexical difference and tie policy. This is a
necessary obstruction for **that pair**. Equalities in this control are
not a bound on all rank errors. Distinct inputs do not prove learnability.
Report both strict pairs and affected queries, grouped concentration and
the fractions for 0 vs >=2 and 2 vs 3 separately. A near match is not an
identity. Never transfer labels. A single cross-component identity makes
the prior partition insufficient; no new ties is not a clean bill of health.

Before a real run fix the resource envelope and expected pilot cost. Do
not schedule a separate ranking sweep. After the L2.88 and joint gates,
attribute errors by input availability only on the allowed development
population; keep lexical text and opponent coverage fixed. Only compare
longer windows or new document support if the diagnostic warrants it.

## 2026-12-28 continuity note, before reading any real token rows

Rio rebooted before i3001 could complete. Its sole permitted successor
is [i3002](../l3-0-isolation-log.zh.md), identical code and inputs. All
i3001 prerequisites above still apply, using the verified successor receipt,
binary roots and order. No token pilot on TRAIN until that readback passes.
See [synthetic boundary validation](../l3-0-visibility-log.zh.md).
