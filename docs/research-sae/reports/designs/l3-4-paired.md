# L3.4b: paired TRAIN readout and dense budget, before panel access

2026-12-29 UTC. This extends [the original lock](l3-1-first.md), not
[the final criteria](l2-series.md). [Sparse reader](l3-4-readout.md) ·
[Graded outcomes](l3-0-graded.md) · [Historical control](../l2-88c-results.zh.md).

## Precommitment

No changes to the original candidate, seed list, exposure, arms, assignment
or endpoints. Do **not** open the development panels under this document.
The executable's package hash, scoring resource caps, custody of all
artifacts and terminal preconditions still need a separate execution lock.

- Use ta3103 roles, tc3101's 42 individual frozen heads, no refit,
  spectral norm <= .25, alpha 0.004739119311605699, no extra multiplier.
  Score every document in one original order. Never pool the three seed
  vectors into a model or treat their predictions as independent topics.
  Evaluate BM25, SAE, frozen hybrid, protected and unprotected hybrids,
  signed WeMM and WeMM + BM25. Save private row-aligned ledgers; join by
  ordinal with a separate order witness on every arm, never implicit zip.
- Primary: protected both minus protected blind graded nDCG@10 on 1,249
  depth questions. Secondary both minus frozen, matched, noise, coarse,
  first and second; matched minus the mean of first and second; both
  minus each external control. Repeat descriptive comparisons without
  protection; contrast the two both arms. Include per-seed differences.
  Retain judged fraction and no-useful/no-gain counts, plus original tie,
  drift and score components in the retrieval ledger. Never use a
  secondary contrast to overturn the primary.
- For each contrast average the three paired differences per query first.
  Sample sorted, distinct outer roots with replacement, exactly as many
  as observed, 4,096 times (NumPy default_rng int32 draws, 34021 depth,
  34023 general, 34027 sensitivity). For each draw, sum all selected
  topic deltas and divide by the selected **topic count**, not the number
  of roots. Use paired percentile 2.5% and 97.5% bounds (linear interpolation)
  and keep a draw hash. These are conditional TRAIN intervals; no
  multiplicity-adjusted, population, or seed-uncertainty claims.
- Check general's fixed 2,048 questions and 1,814 roots. Use all topics for
  the primary retention estimate, then explicitly repeat without the one
  largest group (233 questions). Never substitute the sensitivity result.
  Report if retention depends on that group. Keep all zero outcomes.
- Local scale screen only: primary lower bound positive, depth mean
  protected both minus frozen positive, depth recall@100 and general
  nDCG@10 and recall@100 paired lower bounds vs frozen >= -0.002, and no
  combined visit increase. Exact fixed positive support implies equal
  per-query visits and eligible count across all hybrids, a hard invariant.
  Report mean and nearest-rank p95. Even a pass does not establish a
  breakthrough, justify opening seals or override an inconsistent audit.
- Before scoring: test synthetic 1,249/2,048 role geometry and all 47 arms,
  unequal-root ratio rather than mean of means, row swaps, missing arms,
  seed cancellation, thresholds, zero ties, leakage, per-query cost drift,
  and a conclusion reversed by the largest group. Validate the bootstrap
  independently by explicit expansion on small panels. Use one local
  CPU thread, no live artifacts or GPU.

## Dense reference is not free

Keep the [historical WeMM implementation](../../../../scripts/l2_teacher_dense.py)
and prompt contract as the named reference, not the historical coefficient.
Use the same full PID order, repeated IDs by position and the historical
768 Unicode character document cap, explicitly different from student
token truncation. Use signed FP64 dot products on normalized FP32 vectors,
no positive filter. WeMM alone is the strong baseline. For its secondary
fusion use raw lexical scores B and D + beta B; resolve beta separately
from RMS of each channel centered within the **five exposed** endpoints
per question on the same 256 TRAIN prefix. No other family or hidden
endpoint in calibration. Reject degenerate energy. Store the single
coefficient and checksums before scoring any unseen topic. Direct
calibration over all documents would include the third families, which
[the anchor rule](l3-0-anchor.md) prohibits. Report truncated input
and alias effects rather than equating character and token budgets.

At 4,096 FP32 dimensions, the no-dedup vectors require 35.15 GiB; one
full FP64 development score matrix costs another 56.59 GiB. Stream
document blocks over query groups, do not keep both full matrices.
The [L2 terminal](../l2-88c-results.json) records 41,817.42 seconds
for 279,210 incremental documents. Linear extrapolation gives 95.84 hours
and 129.38 hours with 35% headroom, **not** a GPU authorization or ETA.
First check exact model inputs, distinct slots and legacy overlap,
then lock a small reusable document-only pilot and validate the actual
Chinese cost before any full job. Never use 36 hours from the sparse
encoder for this job, or omit this reference to pass early.
