# L3.0m: bounded dense calibration and readout

Preflight only, 2026-12-29 UTC. No change to [L2.88](l2-88-score.md),
its seven systems, calibration, private files or execution. No T2 readout.

Null: a global scale computed without a full score matrix is not adequate
for tied retrieval. Separate three claims: exact algebra, floating-point
accuracy, and preservation of actual ranks. Use generated data only:

- Direct reference: FP64 full score rows in all-ID order including repeated
  document slots, existing centered() and coefficient(), exact signed dense
  and dense + BM25, including the negatives. No channel truncation.
- Candidate: accumulate centered document scatter by blocks, then contract
  with calibration queries. Keep every document position including repeats.
  Retain direct lexical row energies. Freeze one positive global coefficient
  for all readout rows. Do not use labels or estimates of per-question gain.
- Simpler control: first fix a calibration-only group panel independent of
  readout, reduce direct rows in blocks and discard. No covariance is required.
  Do not change the reference population when comparing algorithms. For a
  real panel, freeze component allocation and the score kernel before scoring.
- Independently compute all per-query metric fields via the full and blocked
  pathways, covering duplicate slots, signed negatives, zeros, a tie over
  rank 1000, a ragged last block and an invalid input. Seeds 17, 41, 103.
  Require coefficient absolute drift <= 1e-12 AND every readout drift <= 1e-12,
  with no changes of cutoff memberships or ties. Force exact cancellation
  on a separate example: test plus/minus one ulp in the coefficient and ensure
  that changed winners or ties fail the acceptance rule even at drift <1e-12.
- Resource comparisons are arithmetic, not measured latency. Compare
  531, 56,789 and 258,042 rows, FP64 d=4096, plus a 256-row calibration case.
  Prefer straight direct calibration for a small panel; authorize neither
  shortcut for real experiments without a locked data and drift audit.
