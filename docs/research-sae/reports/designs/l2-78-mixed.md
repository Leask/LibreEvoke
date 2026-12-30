# L2.78: distinguish compression of an index from removal of evidence

[Series](l2-series.md) · [Half-support loss](../l2-77a-budget.zh.md) ·
[Tile16](../l2-67-tile.zh.md) · [Small-corpus control](../l2-67b-small.zh.md)

## Scope and reason

This CPU cost experiment is independent of D96 refitting, not a way to
pass a failed quality criterion. No new documents, GPU, target data or
sealed labels. Benchmark all 531 already exposed Bengali FIT questions
with unchanged out-of-fold Token192 queries and all 297,265 passages.
Same lexical impact, FP16 values, Q64. No English-domain assumption.
Round the completed query to FP32 once. Measure performance and exact
agreement in this layout only and separately disclose deviations from
the original FP64 ranking metrics. Do not infer encoder latency, disk
savings in PostgreSQL or superiority to a dense index.

L2.67 Tile16 pays for a directory of T+1 int32s on every key, even a
singleton. An exploratory identity-only inventory (no new scores)
found 623,487 / 649,417 lexical keys with DF <= 38 on this collection.
A simple two-layout choice avoids a learned compression decision.

## Frozen representation

Let width=16,384 and T=ceil(N/width). The common map is V+1 int32
original offsets (for per-key counts) and V int32 slots. A nonnegative
slot selects a dense row of T+1 offsets into local uint16 IDs plus FP16
impacts. A negative slot -(1+start) selects an absolute int32 ID run
plus FP16 impacts. Use the local layout iff 4*DF + 4*(T+1) <= 6*DF.
This minimizes per-key bytes of this fixed representation independent
of traffic. No parameter search. Compare against both unchanged global
Heap and Tile16 (including directories) with the same top-100 heap.

In each tile process keys in original query order. Advance a cursor per
short list across increasing tiles, accumulating every posting once.
No grouping of short keys out of order, no double scoring or skipping.
Keep the heap comparison and tie order identical. Include cursor reset
in the timing. Check empty, boundary, last partial tile, threshold ties,
both homogeneous representations and mixed order on synthetic inputs.
Reject any identifier, impact, score-bit or top-100 difference vs both
original layouts. First 32 also compare an independent FP64 score
accumulation and stable sort; all topics compare ranking metrics to
p7503. Do not certify cross-precision equivalence without checking.

## Readout before running

Compile with prior L2.67 flags; one Rio CPU pinned to logical 15,
GPU0 busy on another job. Keep benchmark output isolated from that job.
Time clearing, accumulation, heap and sort for pre-encoded queries,
excluding compilation, Python validation, allocation, network and SQL.
16 warmup questions per layout. Three nonadjacent passes, cyclic
assignment by (pass + query index) mod 3, one time per layout per
query, retain all. Verify serialized array lengths and hash. All scratch
files under the remote L2 tmp root. Paired 4,096 component bootstrap
draws, seed 27801, percentile 95% intervals over mean and p95 ratios.
Treat a footprint win as >=10% below Tile16 and >=25% below Heap.
Require upper confidence endpoints <=1.05 for mean and p95 vs both
for noninferiority, and <1.00 for an actual speed claim vs that layout.
Results conditional on one machine and one pass, not certification.
Report both outcomes, including any failure. No default or code change
to a serving engine.
