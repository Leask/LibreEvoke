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

The implementation in this change is an exact structural prototype. It passes
the current correctness and lifecycle gates, but its transitional duplicated
payload is not eligible as the production default until the storage format is
compacted and a representative PubMed rebuild is measured.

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

- segment payload version 6;
- neutral fold version 3;
- legacy payload and fold readers remain exact fallbacks.

The page-native scorer uses the BMP path only when all of the following hold:

- no active or pending L0 overlay;
- every document slot is visible;
- every semantic run has compatible BMP metadata;
- the query working set remains within the existing 64 MB backend limit.
- the query contains at least one million semantic postings.

Lexical postings are accumulated exactly first. Semantic superblocks are then
ranked by safe bounds. One seed batch of eight b256 superblocks establishes an
initial exact kth score before the executor scans the compact b16 bounds once.
If the seed blocks plus the remaining competitive blocks exceed 25% of all
b16 blocks, it records a BMP fallback and runs the existing exact TAAT path.
This is a cost guard, not an approximation. The one-million-posting floor
prevents the metadata preflight from dominating queries whose exact scan is
already small.

Block count alone is not a sufficient cost model because a selected block can
contain many non-query atoms. The executor therefore has a second guard: if
the number of block-forward records read by the attempt exceeds the semantic
query postings that exact TAAT would have accumulated plus a 4,096-record
startup allowance, the attempt is abandoned. The additive allowance avoids
misrouting tiny indexes while still bounding damage from dense forward blocks
when the number of selected blocks initially appears small.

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

The expanded staged PostgreSQL lifecycle suite passes all 20 gates. The
original 18 cover:

- BMP versus legacy scorer versus full snapshot oracle;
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

Those gates already prove the transitional v6 index recovers correctly; crash
or restart is not a newly observed product failure. The suite now also forces
the BMP scorer after immediate WAL recovery and compares it with both the
legacy scorer and complete snapshot oracle. For cold restart, it captures the
physical exact route before shutdown and requires the same BMP, ordered-block,
TAAT, or materialized authority afterward. This distinction is necessary
because later compaction may legitimately replace segment BMP runs with the
COW ordered-block authority before restart. A future sole-authority format must
pass the same gates again because it changes durable bytes and publication
boundaries.

The C unit suite also includes randomized signed exactness, serialization
round trips, checksum corruption, invalid reference, and invalid superblock
metadata tests.

The same unit suite passes with AddressSanitizer and UndefinedBehaviorSanitizer
enabled. LeakSanitizer is not available on the local macOS runtime; PostgreSQL
RSS and lifecycle behavior remain covered by the staged integration gates.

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

## Single-Authority Packed Representation

The current segment v6 and neutral fold v3 formats append a complete BMP copy
to the existing term-major semantic stream. That dual format was useful for
A/B exactness and fallback development, but it duplicates impacts and is not a
product storage answer.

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

The direct writer removes the original 1.6-1.8x representation-oracle build
penalty. On the current local benchmark it builds 3.2 million postings in
54.8 ms, versus 208-224 ms for the expanded authority builder. At 12.8 million
postings it takes 157-165 ms, versus 378-393 ms. These figures measure the
codec layer, not PostgreSQL publication or model inference, but they establish
that the compact format does not require a second corpus-sized build.

The result agrees with
[Efficiency Optimizations for Superblock-based Sparse Retrieval](https://arxiv.org/abs/2602.02883):
superblock computation and uncompressed metadata can dominate, so compactness
must be designed around the actual traversal. It also follows the BMP/SP cache
lesson by scoring one document block at a time rather than returning to a
corpus-sized random-write score array.

### Product Boundary

This compact codec is an implemented, exact representation oracle; it is not
yet the installed segment authority. Current segment v6/fold v3 writers still
publish the transitional legacy-plus-BMP format. A safe product cutover needs a
new payload/fold version in which maintenance, fold, merge, fallback and query
all read the packed authority. Replacing only the appendix would retain the
duplicate legacy stream and would not solve storage cost.

The next migration is therefore structural but bounded:

1. make the packed term-major impact/delta stream the sole semantic authority
   for new writes;
2. make maintenance, compaction and exact fallback decode that stream while
   query-time BMP uses its b256/b16 skip metadata;
3. switch segment publication and fold atomically to one new format version;
4. reject old payloads as rebuild-required rather than retaining dual runtime
   readers or translating them during queries;
5. rebuild a medium index out of place before any PubMed migration.

The rebuild boundary is deliberate. Segment v6 and fold v3 are transitional
experimental formats, not a compatibility contract worth carrying forward.
Catalog/version detection and a controlled `REINDEX` or drop/create flow are
required, but the installed runtime should contain only the new writer and
reader once qualification completes.

## Why Not Another Cache or Hot Fold

Hot fold and OS page-cache prefetch remain useful secondary optimizations:

- hot fold reduces the number of immutable segment surfaces;
- prefetch lowers cold page-fault latency;
- resident metadata avoids repeated header decoding.

None changes the mathematical amount of score accumulation. They should be
applied after the exact executor reduces competitive work. Otherwise they only
make a 25-million-posting scan somewhat warmer.

## Release Gates

The packed product path may become the default only after all gates pass:

1. Promote the packed block-skipping codec to a new sole-authority segment
   and fold format without duplicate semantic impacts.
2. Rebuild one representative medium index and then PubMed out of place.
3. Confirm exact parity for a broad query suite, including ties and negative
   weights.
4. Measure p50/p95/p99 hot and cold latency, metadata bytes read, postings
   examined, fallback rate, RSS, index bytes, build time, and maintenance
   convergence.
5. Require that fallback queries do not materially regress the legacy TAAT
   p95; `semantic_bmp_fallback` must expose the attempted overhead.
6. Require one-pass publication, or bounded frame-local sizing, without a
   second corpus-sized document-id materialization.
7. Re-run the existing crash/restart BMP parity gates, plus replication,
   VACUUM, fold, compaction, and REINDEX, on the new compact format. This is a
   migration qualification requirement, not evidence of a current v6 recovery
   defect.

The exact b16 selectivity and packed block-skipping results are structural
breakthroughs. Together they show that PubMed does not inherently require 25
million posting accumulations and that exact pruning does not require a second
impact copy. The remaining work is a page-native sole-authority migration and
a representative rebuild, not another cache tweak.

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
