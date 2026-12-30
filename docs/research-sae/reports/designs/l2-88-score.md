# L2.88c: full-corpus reference readout lock

[Parent protocol](l2-88-reference.md) · [Inventory](../l2-88a-inventory.json)

Development diagnosis only. No selection, training, new candidates, or
acceptance. Keep the primary comparison even if the secondary fusion wins.

* Wait for d8801 to release its lock with an intact successful receipt and
  the original code, lineage, mapping and chunk pins. Stop on errors, stale
  owner or any missing block. Do not recover or restart the encoder.
* Use t7011 FIT IDs and labels (531 topics, 3,991 judgments, 5,113 strict
  pairs), p7501 FIT atom IDs and weights, j6612 document blocks and j6613
  document matrix. No mixed panel loader, raw query or raw qrel access.
  Read only the listed FIT rows of the stored j6613 lexical CSR through
  bounded byte ranges; authenticate metadata and selected bytes rather
  than opening a held split to rehash it. Preserve original scaling before
  FP32 rounding. Reproduce p7503 Hybrid, Lexical, Semantic, Token and
  w8505 Band per topic to absolute tolerance 1e-12, including visits where
  available. Band is historical only.
* Score t7011 queries against original, expanded and incremental document
  slots in FP64 blocks. Independently check all original aligned scores
  before applying first-occurrence mapping. Expand to all 297,265 IDs,
  including equal prefixes. On Rio keep only development scores, no text,
  for subsequent error analysis. No approximate neighbours or rounding.
* Freeze lambda = sqrt(sum_q ||D_q - mean(D_q)||^2 /
  sum_q ||B_q - mean(B_q)||^2) in a separate receipt before scoring
  outcomes. B is the archived lexical component and D is WeMM. Evaluate
  D and D + lambda B with signed scores. Sparse systems retain positive
  hits only. Full tie groups split discounts, coverage and hits at the
  cutoffs. Strict preferences are averaged within topic, ties get 0.5.
  Cross-check the first 32 topics for each system with exhaustive sort.
* Report all systems and pairwise contrasts in fixed order, oriented
  student minus baseline where applicable. Sample 243 connected groups
  with replacement 4,096 times (seed 28201) and divide by sampled topic
  count. Percentile intervals are descriptive, not independent evidence.
  Do not infer production latency or bytes from this reference.
