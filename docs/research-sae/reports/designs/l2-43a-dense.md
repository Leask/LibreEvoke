# L2.43a: historical dense control on the same FiQA background

[Series](l2-series.md) · [TRAIN contract](l2-39a-marginal.md) · [Teacher test](l2-42a-frontier.md)

Independent of L2.42a. Before interpreting a change on a small candidate set,
measure the actual gap to PPLX and the overlap of FIT with the local public
LightOn query list. This is an **in-development, old dense comparator**, not
a new strong teacher or a valid independent test. Never select a subset using
overlap, tune the lexical coefficient, or use this for release qualification.

- Match only the 3,096 FIT row IDs in f3901 and b4101. Reuse the 57,600
  nonempty documents and their exact original article order. Read *document*
  vectors only, restoring the 11,013 shortened articles using authenticated
  L1.0 deltas. Never load old mixed query vectors. Verify PPLX FP32 weights,
  1,024 dimensions, unit norms and 8 original + 8 patched re-encodings
  (min cosine >= .999). Batch 8 FIT queries (32, 256, 3,096 prefixes),
  no truncation. Keep only IDs, new query vectors and per-question metrics.
- Report exact and NFKC + casefold + whitespace-normalized text overlap.
  Membership in a public list is neither proof of use nor proof of absence.
- Exhaustive search in FP32 without TF32, with a separate FP16 storage
  sensitivity arm (round D only, no renormalization). Include negative/zero
  dot products in dense ranking. Verify a subset against direct FP64 sums.
  Add a separate FP32 hybrid at 0.1 times FIT top-ten RMS dense / lexical
  from the same background; no label calibration. Report this result even
  when worse. No online teacher, multi-stage search or new query pools.
- All known positives in the denominator, tie expectation. Reuse b4101
  Anchor, Complete (unpruned Q64/D192), All (Anchor plus words); report
  FIT nDCG@10 and Recall@100 and paired deltas (4,096 resamples over
  3,095 components, seed 23901). Report storage for bare arrays only.
  Future candidates must face the frozen methods, not a favorable slice.
  No gate, no readout, no service speed claim, no pressure to win on FIT.
