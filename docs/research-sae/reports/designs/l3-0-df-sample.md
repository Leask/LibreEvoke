# L3.0: which documents should price a semantic posting?

2026-12-29 UTC. Pre-score TRAIN cost audit, not an arm of L2.88 and not
a learning run. [Exact work](../l3-0-posting-work.zh.md) ·
[TRAIN provenance](../l2-64a-judgments.zh.md) · [Series rules](l2-series.md).

## Question and material

When a query changes support, the incremental exhaustive scan cost of
preferring key i to j is DF(i) minus DF(j), with other keys, document
support and lexical terms fixed. Is this order estimated as reliably
from the available supervised documents as from the same number of
uniform corpus rows? Do not assume ANTIQUE is representative of T²,
products, new atoms or another model. No previous failure is attributed
to DF estimation. Check the estimator, not a change in retrieval quality.

Rio L2 j6401 receipt
`12164e1393e8388ff67f03f1355b62f7c201d9b18d3cd37469e48f847bc429d2`
and j6402
`fca32af4f00dc1c0326ba07e8cb54b64c0ecf9aacc469ea7c1ea4037b03c9b31`.
Read verified roles metadata, FIT retention only; read just the ID field
of the common collection for the mapping. No qrels, question text, models
or reserved data. Read all 403,666 shared compact document supports
(72,568,343 postings) and only query-000000 and query-000032 NPZ:
32 questions for arithmetic checks, then exactly 256 FIT queries, the
complete prefix before the mixed shard. Do not open query-000256.
Never use ID order to choose a favorable subset. Read stored positive
FP16 support, no amplitudes in the estimate; vocabulary 32,768. Count
every document ID and each key at most once per document.

## Fixed comparisons

* Exact document frequency over all IDs. Use it even for keys with zero
  postings. For training with a frozen document tower this is the default,
  not a statistic to re-estimate every step.
* J: all 16,263 distinct retained FIT answer positions (all 1,455
  questions, equal answer weights, no grades). J-out: remove
  all answers from the first 256 query threads. Check thread identity,
  not just answer identity. Keep all evaluated questions and corpus IDs.
  Compare J-out with U at its own exact sample size.
* U: one uniform random permutation of all document positions per seed;
  use nested prefixes 1,024, 4,096, size(J-out) and 16,263 without replacement. No
  exclusion of known answers. A separate control M draws 16,263
  without replacement, matched exactly to J on document support length
  (one stratum per integer length). This isolates key composition from
  gross row size, not from topic, collection source or cluster structure.
  It uses all row lengths and is not a cheap alternative to a census.
  PCG64 via default_rng(30130 + s) for U, 30230 + s for M, s=0..31.
  Keep counts and draws distinct from training seeds.
* T: preserve J's multiset of retained answer counts per thread.
  With default_rng(30330 + s), assign requested sizes in descending
  order, uniformly selecting an unused shared thread of sufficient
  size and then that many rows without replacement. No qrels or
  cluster labels beyond the common ID prefix. This is not uniform
  over all possible samples or control for hidden topic mix. M and T
  are separate, not a jointly matched design. A gap vs both does
  not prove a causal selection effect.

## Measures and precommitted action

Always count exact integer DF differences. Compare all unordered pairs
within each original query support. Ignore true ties, count an estimated
tie as half an error. Report the strict reversal and estimated tie rates,
unweighted error, query-macro gap-weighted error and **primary** pooled
error, i.e. the fraction of absolute DF-gap mass misordered with half
weight on ties. Equivalent to the excess work fraction if only one of
two keys could be kept and the cheaper were chosen by this statistic.
This is not a proposal to remove either. A key absent from the sample
has estimated count zero, not missing data. Check actual Q64 width;
allow positive lengths below 64. Do not project this distribution onto
unseen candidate keys, embedding gradients or simultaneous moves.

For each query sum all sampled key counts and scale by N/n. Report signed
relative errors of mean and nearest-rank p95 vs exact, and average absolute
per-query relative error. Compute percentiles within each draw first.
Report every draw and descriptive ranges; these are not independent
query replicates. No significance claim. Check first 32 against explicit
pair counting, exact-vs-exact and reversed order, plus matrix and two-way
count identities. Reproduce the first 32 within the complete readout.

Flag J as unreliable for relative prices on this workload only if its
pooled error exceeds every U draw at equal size. Report if the same
ordering holds for J-out and its matched U. Show M and T separately.
For future changing-support **pilot estimation only**, ask first if
4,096 uniform IDs achieve both absolute mean and absolute p95 errors
within 2% and pooled error <= 1% in at least 30 of 32 draws. If not,
check 16,263 by the same rule; otherwise require exact refresh until new
evidence. Report 1,024 for scale only. Remeasure on any new collection.
A pass is not permission to use estimates for acceptance, to start
training, or to increase posting work. Never use this to select models.

One spare CPU, nice 15, CUDA hidden with the L3 supply lock. Existing
GPU and wait processes undisturbed. Stop on lineage, data, lock or
arithmetic discrepancy, 150 CPU or 210 wall seconds or RSS > 5 GiB.
Preserve failures. Aggregate offline receipts only. No real relevance
scores computed, no new data, no L2.88 or model selection changes.
