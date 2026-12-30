# L3.4f: one text identity for both query encoders

2026-12-29 UTC. [Readout lock](l3-4-paired.md) · [FIT bridge](l3-4-binding.md) ·
[Reader](l3-4-signed.md) · [Training draw](l3-1-first.md).

Before implementing: test the path between the pinned draw and the two
readers. No live data, models, hidden questions, grade decoding, third pairs,
GPU, scoring authorization or experiments on old panels. No modifications
to locked production of document codes, lexical statistics, or the model.
No new selection or judgment. No change to the protected contrast.

## Source and order

- The only calibration source is the existing 256-question FIT projection.
  Verify its student tokens and display identity before calibration; reuse
  the original feature blocks, never recompute the 256 SAE encodings.
- Development is a separate projection. A future custodian must first
  authenticate the draw terminal, role file, document terminals, query
  stack, FIT inputs and a frozen calibration receipt. Verify the raw compact
  role file and the original ordered split digest. Recover **only** depth
  (1,249) and general (2,048), never endpoint IDs from the roles envelope.
  The FIT assignments and reserved list may be hashed as bytes but not
  interpreted here. Full graph disjointness remains an independent
  responsibility of the authenticated roles and grading step.
- Use first QID appearance in qrels, not query file order. Verify source
  bytes and QID order. No grade or PID decode for query encoding.
  Strip source text once; no Unicode rewrite or deduplication. Include
  the phase, role, typed ordinal sequence, source and text in identities.
  Separate role schedules; never extend a batch across a role boundary.

## Encoders and evidence

- Student: the exact right-padded [mSlideOn feature extractor](../../../../scripts/l3_train_features.py),
  original query role, first 509 content tokens, input witness, eight
  rows per batch in sampled order, preserve inactive slots and ties.
  Use the verified ICU query probe independently on the same full text,
  preserving the original sorted distinct term convention. Keep topics,
  words, keys, weights and both feature matrices aligned. No grades.
- Teacher: [original WeMM](../../../../scripts/l11_encode.py) processor and
  [normalized query call](../../../../scripts/l2_teacher_dense.py), no manual
  task prompt. The historical 768-character document cap is not a new
  query rule. Reject unsafe markers across the whole query. Verify actual
  processor tokens against the independent rendering and predicted lengths;
  stop rather than silently truncate over the resource guard (1,024 rendered
  tokens). Stable character-length sort within [0,32), [32,256),
  [256,512), then successive 512-position chunks, final partial included.
  Use batches of four; restore the original order. Check the first two
  solo encodings against the batch with a cosine floor of .998 in each
  role. No role shares these checks, or a vector normalization pass.
- Run each stack in its own process in later deployment. Source and output
  digests must be frozen externally; a digest calculated from an untrusted
  artifact at consumption time does not establish provenance. Expose neither
  individual strings nor private hashes in reports. No new remote runner.

## Rejection checks

On Ann, one numerical thread. Exercise the real role sizes, a permuted
query file, repeated qrel IDs, poison in unused fields and raw UTF-8
edge cases; reject duplicate, moved and missing identities. Use synthetic
deterministic encoders with order-sensitive outputs and exact dimensionality.
Check every assignment, including the single-row tail, short queries with
inactive atoms, no lexical keys, reserved markers beyond character 768,
and a cross-batch permutation not detectable by unit norms. Compare
downstream retrieval reader results with independently indexed features.
Keep the existing FIT API restricted to exactly 256. Never interpret this
as measured model parity or retrieval quality. Stay below 3 GiB process
RSS and 120 seconds for a geometry rehearsal, without persisted vectors.
