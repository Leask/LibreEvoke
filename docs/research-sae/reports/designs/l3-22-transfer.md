# L3.22b: does query amplitude beat rarity within human-checked candidate pools?

2026-12-29 UTC, after [a](l3-22-polqa.md), before model or token outputs.
The strict N/Z transfer pilot is **rejected**, not downscaled: 570 questions,
502 in the same group. N and Z independently pass only the frozen-diagnostic
supply rule. No fitting, readout selection, teacher, paid service or real
T2 changes. No candidate source features at inference. Use no other splits.

## Population, visibility and runs

- Take every globally singleton question with an article-distinct positive
  and negative from N alone, or a pair from Z alone. Each included edge
  exclusive to one source (including comparison with H). Sources can overlap
  in questions: N 142, Z 204, union 280. Primary uses all within-source,
  cross-article, positive/negative pairs equally within source and question,
  then sources equally within question, then the 280 requests equally.
  No recombination of two generators into a single source contrast.
- The retrieval pool is **all** valid mapped passages of those 280 requests:
  2,988 passage IDs including shared and H nominations. Do not filter by
  title, text length, grade or candidate generator. Query text only, exact
  passage_wiki body only. Report text mismatch counts, truncation and
  tokenizer aliases. No model training, no official test, and no claim of
  near-duplicate exclusion, representative sampling or unexposed pretraining.
- Lock UTF-8 SHA-256 order by L322/q/ plus decimal question ID and
  L322/d/ plus original paragraph ID, independent of grade and file order.
  Use checked [frozen CPU path](../../../../scripts/l3_train_features.py)
  with [token witness](../../../../scripts/l3_visibility.py), Q64/D192, k32,
  consecutive batches of 8, last partial as-is. Validate every input
  including truncation and every output. Stop on nonfinite data, prefix,
  source, digest, visible cross-question alias or role mismatch. Preserve
  any same-question aliases as distinct IDs. A single encoder session;
  stages through 32, 256 and all rows on each side, never re-encode a
  completed row. One local numerical thread, at most 6 GiB peak and 2,400 s
  for encoding, 600 s for evaluation. Preserve only anonymous posting arrays,
  order digests and aggregate receipts in single-writer private
  scratch. No query texts, raw IDs or labels saved there. Verify all byte and
  source pins and reconstruct the binding anew before use. No sharing or export.

## Scores and contrasts

Use native nonnegative sparse dot plus 0.004739119311605699 times BM25
(L3.21, no tuning; this is **not** calibrated for Polish). Unicode word
analyzer, query terms once, log1p IDF, k1=1.2, b=.75; count TF over the
untruncated exact text. Semantic codes already FP16, query changes and
accumulations in FP64 in ascending key order. Keep the active query sum.
Document coefficients and keys identical in all cases.

- Primary: native hybrid minus allocation proportional to log((N+1)/(DF+.5))
  on the original query keys plus the same lexical scores. Constant query
  mass matters in the hybrid. Include [L3.21](../l3-21-support.zh.md)
  equal positive allocation and mean of the active shares from all other
  questions using each key (unseen key = 1 / own active count, then normalize).
  Report native and rarity without lexical, and lexical alone.
- Factorial diagnostic: high = DF > 10%, remaining = low. Replace weights
  by rarity **within** high, low, both or neither, separately retaining the
  original total weight in each band. Use the mean of the two restoration
  orders for each band's marginal gain. The residual between both replaced
  and plain rarity measures between-band allocation, not a pure context
  effect. One negative control: mask all high keys with no renormalization;
  count lost eligibility and scoring changes. Do not invent a cutoff afterward.
- Report nDCG@10 and R@100 on **known** positives in the 2,988 union with
  tie-averaged positive scores, zero scores not admitted. Report known
  negative and unknown top-ten fractions (use ten slots including missing),
  query-specific sum of DF on semantic and lexical sides, mean and nearest-rank
  p95 and lost support. These are pool metrics, not full Wikipedia scores,
  and unjudged items are not training negatives. Pairwise wins give a half
  for a tie including two zeros.
- Paired 4,096 percentile bootstrap (NumPy default_rng 32201, int32 topic
  resampling; one common stream, 2.5/97.5 linear percentiles). Report N and Z
  sign separately. Conditional on the corpus and lookup, not a population
  or family claim. Require a strictly positive primary lower endpoint,
  positive point differences within both sources, and positive mean known
  nDCG difference before attributing useful discrimination beyond rarity.
  If the condition fails, stop this line on this panel. Even if passed,
  only motivate an independently locked TRAIN contrast. No new run on
  this material, no post-hoc tuning, no changes to T2 or product.
- Verify all raw scores by a second accumulation, ties and top ranks
  independently, status, work invariants and sources. The first results
  on this panel are descriptive, not model selection.
