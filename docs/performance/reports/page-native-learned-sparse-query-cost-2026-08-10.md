# Page-Native Learned-Sparse Query Cost

Date: 2026-08-10

## Decision

The PubMed latency problem is not primarily a cache problem. The hot query
still performs exact term-at-a-time accumulation over about 25 million
postings and writes scores for almost six million documents. Keeping pages hot
removes page faults, but does not remove the decoding, multiplication, branch,
or random score-array write work.

The viable exact path is a block-forward learned-sparse executor:

```text
query lexical terms
    -> exact lexical accumulation
query semantic terms
    -> b256 conservative superblock bounds
    -> b16 conservative fine bounds
    -> exact forward scoring for competitive b16 blocks only
    -> exact top-k
non-selective bounds
    -> abandon BMP attempt
    -> existing exact TAAT path
```

This is based on BMP rather than a conventional BM25 WAND assumption. Learned
sparse indexes have longer queries, smaller vocabularies, higher-DF posting
lists, and different score distributions; the BMP paper identifies precisely
this mismatch and proposes document-range block filtering for rank-safe search.
See [Faster Learned Sparse Retrieval with Block-Max Pruning](https://arxiv.org/abs/2405.01117).

The implementation now publishes one exact compact semantic authority in
segment payload version 7 and neutral fold version 4. Local correctness and
lifecycle gates, plus an isolated 100,000-row PubMed sidecar, pass on that
format. A representative full PubMed rebuild is still required before claiming
that deployment storage, build cost, and latency are solved at production
scale.

## Production Evidence

The read-only Shadow PubMed audit used:

- index size: about 182 GB;
- document slots: 8,214,026;
- query: `machine learning`, `k=100`;
- query terms: 104;
- exact query postings: 25,030,081;
- documents receiving a score: 5,953,678;
- semantic postings: 24,457,468, or 97.7% of query posting work;
- hot exact TAAT latency before this structural prototype: about 0.35-0.38 s;
- cold latency: about 1.15 s after the earlier page-reader repair.

The same exact score surface was audited at several fixed document block
sizes. A block is competitive only when its conservative maximum can still
reach the exact final kth score.

| Block | Competitive postings | Competitive documents | Bound bytes |
| ---: | ---: | ---: | ---: |
| 8 | 0.443% | 0.153% | 148.9 MB |
| 16 | 2.334% | 1.193% | 119.1 MB |
| 32 | 12.050% | 8.296% | 87.7 MB |
| 64 | 43.286% | 36.439% | 59.0 MB |
| 128 | 85.887% | 81.760% | 36.5 MB |

The b16 result is the important signal: only 584,289 of 25,030,081 postings
belong to competitive blocks, covering 98,016 document slots. The existing
b128 ordered path cannot exploit this because its bounds remain competitive
for most of the corpus. A coarse block is therefore useful only as a directory
level; it cannot be the final pruning unit.

The raw read-only result is retained outside the repository at:

```text
/tmp/ii42-shadow-pubmed-machine-learning-block-cost-20260810.json
```

## Implemented Exact Structure

The new `ii42_semantic_bmp` module builds a signed, exact block-forward index:

- b16 document blocks;
- b256 superblocks containing 16 b16 blocks;
- a sorted term directory;
- outward-quantized per-term block minima and maxima;
- outward-quantized superblock minima and maxima;
- block-major forward records with 16-bit document masks;
- exact float impacts;
- format checksum and strict structural validation.

Signed query weights and signed document impacts are supported. Bounds select
the correct minimum or maximum impact according to the sign of the query
weight and are rounded outward. Pruning uses strict `< kth`, not `<= kth`, so
equal-score ties remain exact.

The structure is stored in:

- segment payload version 7;
- neutral fold version 4;
- one packed impact/delta stream used by query, exact fallback, merge,
  compaction, and fold.

Semantic impacts are no longer copied into generic legacy posting runs. Version
6 payloads and version 3 folds are rejected as rebuild-required rather than
carried as a second runtime authority.

The page-native scorer uses the BMP path only when all of the following hold:

- no active or pending L0 overlay;
- every document slot is visible;
- every semantic run has compatible BMP metadata;
- the query working set remains within the existing 64 MB backend limit.

Lexical postings are accumulated exactly first. Semantic superblocks are then
ranked by safe bounds. One seed batch of eight b256 superblocks establishes an
initial exact kth score before the executor scans the compact b16 bounds once.
If the seed blocks plus the remaining competitive blocks exceed 25% of all
b16 blocks, it records a BMP fallback and runs exact compressed TAAT over the
same packed authority. This is a cost guard, not an approximation or a switch
to a legacy representation. Active L0 surfaces use the existing exact
streaming/projected route until maintenance seals them into the compact
authority.

Telemetry now preserves failed-attempt cost instead of hiding it:

```text
semantic_bmp_attempted
semantic_bmp_fallback
semantic_bmp_query_path
semantic_bmp_super_ref_reads
semantic_bmp_ref_reads
semantic_bmp_record_reads
semantic_bmp_postings_examined
```

## Synthetic Exact Benchmark

The focused C benchmark uses one million documents, 64 query terms, and 3.2
million postings. Results are medians of five runs on the local Mac.

| Distribution | TAAT | BMP | Posting fraction | Exact |
| --- | ---: | ---: | ---: | ---: |
| clustered high-score head | 12.73 ms | 6.75 ms | 1.0% | yes |
| uniform adverse case | 12.76 ms | 361.43 ms | 100.0% | yes |

The clustered case gives a 1.89x speedup while preserving byte-identical top-k
scores. The adverse case proves that BMP must not be mandatory. The in-memory
benchmark intentionally runs BMP to completion so it exposes the pathological
cost; the PostgreSQL executor has the 25% route-abandon gate and falls back to
TAAT instead.

This distinction matters. A cache would make both rows warmer but would not
change the 1% versus 100% posting work. The structural gate changes work.

The first benchmark deliberately made every indexed term a query term. A
second benchmark separates corpus and query sparsity: 100,000 documents,
1,024 indexed terms, about 128 active terms per document, and only 64 query
terms. It contains 12.8 million corpus postings and 800,000 query postings.

| Distribution | TAAT | Full BMP | Query postings scored | Forward records read | Record/query ratio | Guard |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| clustered high-score head | 2.29 ms | 1.61 ms | 1.008% | 64,512 | 0.0806 | keep BMP |
| uniform adverse case | 2.31 ms | 118.92 ms | 100.0% | 6,400,000 | 8.0 | fall back |

The full in-memory benchmark intentionally does not abort. This exposes the
cost curve and verifies exactness. The PostgreSQL scorer uses the new record
budget and stops the adverse route before reading all 6.4 million records.
The clustered case remains useful even after accounting for the non-query
atoms: it is exact and 1.43x faster on the local scalar path.

## Correctness and Lifecycle Evidence

The staged PostgreSQL lifecycle suite passes all 20 gates. They cover:

- compact scorer versus streaming fallback versus full snapshot oracle;
- signed exact scoring;
- insert lexical visibility before semantic completion;
- update and delete MVCC behavior;
- semantic completion and stale-version rejection;
- crash recovery;
- ordinary maintenance reuse of completed semantic postings;
- VACUUM retirement convergence;
- cold restart;
- REINDEX;
- fused and field-aware multicolumn modes.

The suite forces the compact scorer after immediate WAL recovery and compares
it with both compressed fallback and the complete snapshot oracle. For cold
restart, it captures the physical exact route before shutdown and requires an
equivalent compact, ordered-block, TAAT, or materialized authority afterward.
It also mutates a version 4 fold to version 3 and requires a rebuild-required
error, proving the runtime does not silently retain the experimental authority.

The C unit suite also includes randomized signed exactness, serialization
round trips, checksum corruption, invalid reference, and invalid superblock
metadata tests.

The migration revision before the final exact-bound reader fix passed with
AddressSanitizer and UndefinedBehaviorSanitizer enabled. The final reader fix
passes direct C unit, isolated PostgreSQL regression, and all lifecycle gates.
The local macOS CMake wrapper currently stalls before executing a fresh
sanitizer binary, and LeakSanitizer is unavailable on this runtime; neither is
reported as a current final-build sanitizer pass.

## Native FIQA Closure

The structural prototype was also rebuilt through the staged PostgreSQL 18
extension against the real FIQA corpus, not a generated unit fixture:

- 57,638 documents;
- 854.04 seconds for the full SAE build;
- about 44-46 MB build-backend RSS during the observed inference phase;
- 387,301,376 index bytes, or 369 MB;
- zero L0 records after publication;
- valid, query-ready, semantically converged status after restart.

The size is intentionally disqualifying evidence for the dual format: this
medium corpus already demonstrates that appending a full forward BMP copy to
the legacy exact stream is not a product storage answer.

Six public `ii42_search(...)` queries were compared with BMP routing enabled
and with the legacy exact scorer forced. The guarded and legacy top-100 rows
were identical for every query. All six queries contained only 0.3-0.6 million
semantic postings, so the production route now rejects BMP before allocating
or reading its bounds. Guarded/legacy p50 ratios ranged from 0.967 to 1.033,
which is measurement noise around the same route.

For diagnostic purposes the route was then forced for the first query. The
forward prototype read 113,133 records and 16,486 exact semantic postings,
then correctly abandoned the route. Before the earlier route fix, the same
query read 473,143 forward records and made public p50 1.69x slower than the
legacy scorer. A smaller seed batch, a total-block rather than remaining-block
25% gate, and the minimum-work floor remove that product regression while
preserving forced-path coverage in integration tests.

The raw evidence is retained outside the repository:

```text
/tmp/ii42-fiqa-semantic-bmp-ab-20260810.json
/tmp/ii42-fiqa-public-search-ab-route-v2-20260810.json
/tmp/ii42-fiqa-public-search-ab-min-work-v3-20260810.json
```

### Query-local coarse-directory reuse

The page-native scorer now decodes each selected term run's b256 references
once per query. Superblock admission, b16 bound expansion, and exact record
resolution share that query-local directory instead of rereading the same
packed b256 metadata in each phase. The cache is bounded by the existing
64 MB query-working-set gate. A query whose complete directory would exceed
the gate retains the prior bounded streaming reader instead of abandoning BMP
or allocating index-sized backend state. The durable format, publication path,
and lifecycle are unchanged.

An isolated v7 NFCorpus index with 2,063 real documents was used for a direct
old/new binary comparison. Four corpus queries produced byte-identical top-100
document and score hashes under forced BMP and exact fallback. Three queries
used BMP; one crossed the existing 25% work guard and fell back exactly.

| Query | Old BMP median | Cached BMP median | Change |
| --- | ---: | ---: | ---: |
| PLAIN-1008 | 13.202 ms | 13.023 ms | -1.4% |
| PLAIN-1018 | 10.806 ms | 10.109 ms | -6.5% |
| PLAIN-102 | 16.007 ms | 14.480 ms | -9.5% |
| PLAIN-1028, guarded fallback | 21.817 ms | 19.338 ms | -11.4% |

This removes one verified source of repeated metadata work, but it does not
make latency corpus-size invariant. For the earlier FIQA trace, the exact
scorer still examined 14,631 semantic postings and 4,641 exact records,
compared with 380 postings and 281 records for NFCorpus. Remaining ratios must
therefore be attributed primarily to useful posting and record work, not to
the eliminated b256 rereads. A batch-local fine-reference cache was also
tested and rejected: page validation already makes those reads cheap, while
the extra lookup and memory traffic made the FIQA scorer slower.

The complete FIQA product index was also checked with the same ten-query,
three-repeat workload after one warm-up query and a PostgreSQL restart for each
binary. The prior streaming binary measured p50 219.699 ms and p95 478.505 ms;
the bounded cache measured p50 221.444 ms and p95 459.700 ms. The p50 result is
noise-level and does not justify a broad latency claim, while the 3.9% p95
reduction is directionally consistent with the NFCorpus result. All ten
queries separately matched the complete snapshot oracle at top 100. The cache
is therefore retained as a bounded exact metadata optimization, not presented
as the solution to high-DF posting work.

## Single-Authority Packed Representation

Segment v7 and neutral fold v4 replace the experimental dual format. Semantic
values exist once in a packed term-major impact/delta stream; b256 and b16
metadata are skip directories over that stream. All durable publication and
read paths now share this authority.

The representation study rejected an initially attractive block-major-only
layout. It stored exact impacts by document block and let term references point
into those blocks. Selective BMP was fast, but adverse exact fallback had to
chase impact locations through millions of small records. The sparse fallback
took about 118 ms versus 12-13 ms for the direct term-major baseline. A cache
could not repair that access pattern, so the layout was rejected.

The surviving representation is a block-skipping posting stream, not a second
index. Its single score authority consists of:

- one term-major exact float impact stream;
- one per-term compressed document-delta stream using a fixed 1, 2, or 4-byte
  width selected from that term's maximum delta;
- one sorted term directory containing the first document, posting count and
  delta width;
- fixed 16-byte b256 references containing the first fine reference and exact
  impact offset;
- fixed 5-byte b16 references containing a local block id, 16-document mask,
  and outward-quantized minimum and maximum impacts.

The exact impacts exist once. The compressed document deltas are the
sequential traversal authority; the masks and bounds are skip metadata over
that same stream. Selective queries use b256/b16 bounds and score only
competitive records. Non-selective queries abandon pruning and decode the
term-major deltas sequentially. This is the same structural principle as a
document-ordered posting list plus block-max skip data, adapted to learned
sparse b16 forward scoring.

The format now has an actual checksummed little-endian serializer and strict
deserializer, not only a byte-count estimate. Unit coverage includes signed
top-k parity after serialization, randomized exactness, and one-byte corruption
rejection.

### Storage and Query Results

The two synthetic shapes expose different metadata regimes:

| Corpus shape | v2 forward BMP | Rejected expanded hybrid | Packed single-impact authority |
| --- | ---: | ---: | ---: |
| 3.2M postings, 64 indexed/query terms | 25.485 B/posting | 17.251 B/posting | **11.251 B/posting** |
| 12.8M postings, 1,024 indexed/64 query terms | 14.509 B/posting | 12.503 B/posting | **8.004 B/posting** |

The serialized packed files are 36,003,656 and 102,450,312 bytes respectively.
The second result is approximately the old uncompressed 8-byte
`(docid, impact)` baseline while also carrying the two-level pruning directory.
The first shape is intentionally adverse for metadata because every posting
creates a separate term/block reference. It still uses 56% of the transitional
duplicated format.

| Corpus shape | Direct TAAT | Expanded BMP | Packed adaptive | Packed fallback | Route |
| --- | ---: | ---: | ---: | ---: | --- |
| 3.2M sparse/clustered | 13.070 ms | 6.604 ms | **11.342 ms** | 18.988 ms | BMP |
| 3.2M sparse/uniform | 13.298 ms | 340.024 ms | **34.841 ms** | 19.358 ms | fallback |
| 12.8M dense/clustered | 2.243 ms | 1.514 ms | **1.320 ms** | 3.437 ms | BMP |
| 12.8M dense/uniform | 2.423 ms | 115.029 ms | **13.223 ms** | 3.560 ms | fallback |

All rows return identical top-k document IDs and scores. In the dense clustered
shape, the packed path reads 4,032 query-term references and scores 8,064 of
800,000 query postings. In both uniform shapes, the executor observes 64
consecutive b256 ranges that cannot establish a pruning boundary, abandons BMP,
and runs exact compressed TAAT over the same authority. This bounds the
pathological route at 13-35 ms instead of 115-436 ms.

The packed fallback remains about 1.45x slower than the benchmark's raw
32-bit-doc-id TAAT because it decodes compressed deltas. That is a measured
space/time trade rather than hidden duplicated state. The adaptive total also
includes the failed bound preflight, so it is higher than the fallback alone.
Before product promotion, a real query trace must determine whether the 64
superblock abandon point minimizes p95; it must not be tuned to one dataset.

The compact codec now has a direct runs-to-packed writer. It uses a bounded
term-local sizing pass to choose each term's fixed delta width, allocates the
final arrays once, and writes the packed authority without first constructing
the expanded BMP. A strict unit gate requires its serialized bytes to be
identical to the original expanded-to-packed oracle, including checksums and
outward-quantized bounds. A caller-owned `serialize_into` path also lets the
publication layer write into its final immutable buffer without another
serialized copy.

The page publication caller invokes `ii42_segment_payload_serialize()`
directly; it does not call `ii42_segment_payload_serialized_size()` first.
Consequently the standalone size API cannot create a second publication
prepass. Delta-width discovery remains bounded to the current term's runs
inside the one publication operation rather than rebuilding or re-inferring
the corpus.

The direct writer removes the original 1.6-1.8x representation-oracle build
penalty. On the current local benchmark it builds 3.2 million postings in
238.715 ms, versus 663.822 ms for the expanded authority builder. At 12.8
million postings it takes 743.055 ms, versus 1,485.388 ms. These figures
measure the codec layer, not PostgreSQL publication or model inference, but
they establish that the compact format does not require a second corpus-sized
build.

The result agrees with
[Efficiency Optimizations for Superblock-based Sparse Retrieval](https://arxiv.org/abs/2602.02883):
superblock computation and uncompressed metadata can dominate, so compactness
must be designed around the actual traversal. It also follows the BMP/SP cache
lesson by scoring one document block at a time rather than returning to a
corpus-sized random-write score array.

### Product Boundary

The sole-authority cutover is implemented. New segment and fold publication,
query-time BMP pruning, exact fallback, merge, compaction, and fold all consume
the same packed stream. Generic semantic posting runs are no longer written,
and the runtime rejects version 6 payloads and version 3 folds instead of
translating them during queries.

Local C unit tests, isolated `pg_regress`, and the 20-gate SAE lifecycle suite
pass. The lifecycle coverage includes CRUD, asynchronous semantic completion,
VACUUM, crash recovery, cold restart, REINDEX, multicolumn modes, and compact
versus streaming exact parity.

An isolated PostgreSQL sidecar on Shadow rebuilt 100,000 real PubMed rows into
a title-only v7 SAE index:

- build time: 937.737 seconds;
- index size: 170,909,696 bytes;
- public warm-query wall time, including a new `psql` process: 0.42-0.56
  seconds across three probes;
- insert was lexically visible before semantic inference and converged in
  about 661 ms;
- update, delete, maintenance, exact A/B probes, and cold restart passed.

The sidecar exposed one important integration defect: outward-quantized block
bounds were reused as exact materialized-block bounds, violating the generic
layout validator after an update created multiple semantic runs. The reader
now recomputes exact materialized minima and maxima from decoded impacts while
retaining conservative quantized metadata for pruning. The repaired candidate
passed the same update/delete/restart sequence.

The compact route adaptively fell back for the tested 100,000-row title-only
queries because more than 25% of their small, high-density b16 surface remained
competitive. The fallback decoded the same packed authority and remained
exact; it did not read a legacy stream. The full 8.2-million-row PubMed oracle
predicts only 2.334% of query postings and 1.193% of document slots are
competitive for `machine learning`, but only an out-of-place full rebuild can
confirm that selectivity, index size, publication memory, and tail latency in
the deployed format.

The product boundary is therefore narrower now: representation authority,
direct publication, correctness, and medium-smoke lifecycle are complete. A
large PubMed rebuild and workload remain mandatory before declaring the
deployment-cost problem solved.

#### Sole-authority FIQA rebuild

The installed PostgreSQL 18 extension subsequently rebuilt the complete FIQA
corpus directly into the product format, without first publishing or retaining
a legacy posting authority:

- 57,638 source documents;
- metapage storage version 3, segment payload version 7, and fold version 4;
- 500.67 seconds to build with one validated remote CUDA/fp16 accelerator and
  two local CoreML workers;
- 221,872,128 bytes immediately after publication, compared with 387,301,376
  bytes for the earlier dual-format experiment, a 42.7% reduction;
- 27,084 reachable blocks, no delta records, and no trailing unpublished
  blocks immediately after publication;
- valid, query-ready, runtime-signature-matched, and semantically converged
  status before and after a PostgreSQL restart.

The build-time improvement over the earlier 854.04-second run is not attributed
to the format alone because the runtime topology differed. The size result is
directly comparable and closes the duplicate-authority storage objection for
this corpus.

The full index also passed an explicit mutable-lifecycle probe. An inserted
document was visible through lexical atoms before semantic completion. A
same-transaction update to another lexically representable document was
visible at rank 15 before commit. A semantic-only update became visible after
the asynchronous worker completed, the old version disappeared, and deletion
was immediately hidden by the MVCC overlay. VACUUM reclaimed retired pages,
semantic pending work returned to zero, and the source table returned to
57,638 rows. Short churn windows can still raise the stable document-slot high
watermark until compaction removes all posting and event residency; the fixed
live-set lifecycle gate separately requires and observes a plateau after
repeated convergence cycles.

One exact page-native diagnostic used 53 query atoms. The compact executor
examined 6,892 semantic postings before the 25% work guard selected exact
packed TAAT. The fallback decoded 514,978 postings and scored 56,769 document
slots. Its top-k matched the complete snapshot oracle. Both routes consumed the
same v7 packed stream.

Ten representative FIQA-style queries were each run three times through the
public `ii42_search(...)` entrypoint after restart. The warm end-to-end
distribution was:

| Samples | p50 | p95 | Minimum | Maximum |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 220.744 ms | 484.820 ms | 48.191 ms | 492.260 ms |

The first post-restart query took 968.243 ms while the local query compiler was
loaded. Per-query warm medians ranged from 48.457 ms to 491.031 ms. The range
tracks useful work rather than model inference alone: fast queries scored
746-6,337 documents and decoded 66,932-207,239 postings, while the slowest
queries scored 52,698-56,854 documents and decoded 379,087-691,470 postings.
For the 53-atom diagnostic, warm query encoding took 34-38 ms and the native
scorer took 327-330 ms. The remaining tail-latency problem is therefore
high-document-frequency exact accumulation, not a compatibility reader or a
second posting authority.

#### Exact packed-stream follow-up

The exact fallback originally reconstructed every 16-document semantic block
through separate BMP metadata and record range loads. That retained exactness,
but turned a high-DF fallback into millions of small page-range operations.
The v7 reader now keeps a query-pinned cursor over the canonical packed term
stream and decodes document deltas and contiguous impacts in bounded windows.
It does not materialize a second posting authority and does not change the
segment, fold, scoring, or lifecycle contract.

On the same local FIQA v3 index, ten real FIQA queries with two warm samples
each produced the following end-to-end distribution after this change:

| Samples | p50 | p95 | Minimum | Maximum |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 125.984 ms | 151.139 ms | 76.113 ms | 158.926 ms |

All repeated top-100 result hashes were stable. A preceding run of the same
stream reader measured 116.845 ms p50 and 149.176 ms p95, so the useful claim
is the approximately 120-150 ms warm band rather than a difference between
those two noisy local samples. The prior v7 reader reported 220.744 ms p50 and
484.820 ms p95. Build, C unit tests, the 83-gate page-native parity suite, and
the 25-gate SAE CRUD/restart/crash lifecycle suite all pass.

The BMP admission gate also no longer requires a complete query-local
document-length vector. If a resident shared vector exists, it is reused. If a
query-local vector still fits inside the fixed 64 MiB exact-query working-set
limit, the existing contiguous path remains selected. Only when that vector
would push BMP over the limit does the lexical prepass read document lengths
from query-pinned document blocks in posting order. This preserves exact BM25
normalization while allowing semantic BMP pruning to remain eligible under
large-corpus or shared-arena pressure instead of immediately falling back to
full TAAT accumulation.

The coarse two-level pass also no longer reserves the flat-fallback upper-bound
and ranking arrays before it knows that fallback is necessary. If fallback is
entered, the upper-bound array is allocated under the same 64 MiB gate, the
nonzero remaining blocks are counted, and the ranking array is sized to that
count rather than every corpus block. Queries completed by normal superblock
pruning therefore avoid approximately `0.75 * document_count` bytes of unused
scratch space. If the actual fallback surface still exceeds the cap, the route
fails closed to the exact streaming scorer.

This is not yet a PubMed or arXiv scale closure. The extant Elm PubMed index is
an old transitional metapage-v2/neutral-fold generation and is correctly
rejected by the current sole-authority v3 binary. It was restored unchanged
after a compatibility probe. Representative latency, RSS, posting counts, and
BMP fallback rates require an out-of-place v3 rebuild; translating the old
index or weakening the runtime contract would reintroduce the compatibility
debt removed by the product cutover.

## Why Not Another Cache or Hot Fold

Hot fold and OS page-cache prefetch remain useful secondary optimizations:

- hot fold reduces the number of immutable segment surfaces;
- prefetch lowers cold page-fault latency;
- resident metadata avoids repeated header decoding.

None changes the mathematical amount of score accumulation. They should be
applied after the exact executor reduces competitive work. Otherwise they only
make a 25-million-posting scan somewhat warmer.

## Release Gates

The packed product path may become the default only after the remaining gates
pass:

1. The complete FIQA rebuild is closed; rebuild PubMed out of place.
2. Confirm exact parity for a broad query suite, including ties and negative
   weights.
3. FIQA p50/p95, postings, index bytes, build time, restart, and maintenance
   evidence are closed. Add p99, controlled cold-cache measurements, and the
   same matrix at PubMed scale.
4. Require that fallback queries do not materially regress the former raw
   TAAT p95; `semantic_bmp_fallback` must expose the attempted overhead.
5. Direct one-publication-pass PostgreSQL integration is closed on complete
   FIQA. Requalify publication RSS and duration on PubMed.
6. Re-run replication, VACUUM, fold, compaction, restart, and REINDEX at
   representative scale. Local lifecycle coverage is complete; scale and
   replica qualification remain.

The exact b16 selectivity and packed block-skipping results are structural
breakthroughs. Together they show that PubMed does not inherently require 25
million posting accumulations and that exact pruning does not require a second
impact copy. The sole-authority migration is implemented; the remaining work
is representative rebuild and workload qualification, not another cache tweak.

## Related Work Boundary

- [BMP](https://arxiv.org/abs/2405.01117) is the direct rank-safe algorithmic
  basis for small document blocks and forward scoring.
- [Dynamic Superblock Pruning](https://arxiv.org/abs/2504.17045) supports a
  two-level directory, but the PubMed evidence shows coarse bounds alone are
  too loose.
- [Efficiency Optimizations for Superblock-based Sparse Retrieval](https://arxiv.org/abs/2602.02883)
  supports lightweight superblock traversal and traversal-aware compression.
- [Approximate Cluster-Based Sparse Retrieval](https://arxiv.org/abs/2404.08896)
  supports segmented bounds, but its approximate controls are not enabled in
  this exact product path.
- [Seismic](https://arxiv.org/abs/2404.18812) combines aggressive static
  pruning with forward scoring. Static relevance loss is outside the current
  exactness contract, but its forward-index separation reinforces the need to
  stop random score-array writes over the full corpus.
- The [official BMP implementation](https://github.com/pisa-engine/BMP) is the
  closest implementation reference. II42 must still adapt the design to
  PostgreSQL MVCC, convergent segments, folds, and exact fallback.
