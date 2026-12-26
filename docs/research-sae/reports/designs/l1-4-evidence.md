# L1.4: recover evidence before aggregation

Freeze before scoring. [L1.3](../l1-3-select.zh.md) could estimate magnitude
better than sign. Determine whether the limitation is the two-score input.

- Reuse pinned ESCI small US data. One representative per L1.3 normalized
  query group, lowest ID, SHA-256 key order. First 4096 FIT and 1024 tune
  groups from their respective L1.3 training partitions; first 2048 groups
  of the public test partition not present in any train partition. Sampling
  uses no grades. Open those labels only after calibration. No other test
  groups, BEIR locked set or production DB. No claim of official benchmark
  scores or absence of overlap in foundation model pretraining.
- Title first 500 characters, ID order ties. Frozen SlideOn Q64/D384
  and BM25 over the label-free sampled product catalog. Standardize the two
  scores within the full judged list. Initial ranking z(S)+.2 z(B). Preserve
  every candidate, reorder only its first 20. Use the full judged denominator
  for nDCG@10 (1/.1/.01/0) and R@10 (any positive grade). Exclude only
  zero-ideal questions. Compare the starting blend and the best tune-only
  fixed convex mix (lexical shares 0, 1/6, 1/3, 1/2, 2/3, 1).
- Identical padded MLP and initial-position swap-weighted RankNet loss as
  L1.3, six epochs, 128 per batch, AdamW .002, seeds 41/43/47. S: two
  scores and their list transforms. T: S + word coverage and order.
  X: T + number and alphanumeric evidence. A: S + per-atom coverage,
  contribution and within-list competition. XA: both families. Only the
  designated blocks are nonzero. No raw IDs or teacher in the student.
  Select one rich arm on mean tune nDCG@10 (ties T, X, A, XA), one fixed
  mix, and the stronger control between fixed and S. Report all arms as
  diagnostics; do not reselect. One offline Qwen3-Reranker-0.6B comparison
  on the identical 20 using only question and title. Zero-shot prompt
  frozen in code before evaluation. It is not an oracle.
- Direction diagnostic: one pair per query chosen before grades from
  disagreements between sparse and lexical rankings within first 20.
  Maximize absolute discount difference times the smaller standardized
  score gap; ties in initial order. Report balanced accuracy of preferring
  the higher grade on unequal-grade pairs; ties give half credit. This is
  not L1.3's query-level intervention metric.
- Advance the winning feature family only to a separate transfer study
  if test mean gain >=.003 against the locked stronger control, paired
  query bootstrap 95% lower bound >0 (4000 draws), each seed positive,
  gain also positive vs starting blend, mean R@10 loss <=.005 and no
  candidate loss. No sweeps, refit on holdout, deployment or assumptions
  that per-document side data is free. If not met, report the negative
  result. Report product overlap and a separate unseen-products slice.
