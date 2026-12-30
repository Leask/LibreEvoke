# L2.67: Can shorter document IDs preserve every score and save CPU time?

[Series](l2-series.md) · [Source](../l2-64-prior.zh.md) · [Earlier kernel](../l2-43b-measure.zh.md)

This is the physical cost control for the model budget, not a new
relevance hypothesis. Smaller D did not preserve all ranking gains in
L2.64. Before throwing away evidence, test how far the same weights,
posting identities and DF-work go with exact storage alone. Unlike
[BMP](https://research.engineering.nyu.edu/~suel/papers/pulse-sigir24.pdf)
we never skip a block. Like that work we can encode a document relative
to its block. [Lin and Trotman](https://cs.uwaterloo.ca/~jimmylin/publications/Lin_Trotman_IRJ2017.pdf)
illustrate why fewer bytes need not mean lower latency. No change to
the product layout, training, readout or current encoding job.

## Lock

Only the frozen ANTIQUE TRAIN Hybrid, not the failed Relative learner.
Require j6402 and j6403 receipts, locks, model shard and matrix hashes.
Use the 1,455 fit questions in fixed order and all 403,666 answers.
Do not load judgments. The query shards include additional rows; slice
to fit at ingestion. Apply the frozen lexical factor before FP32 casting,
semantic keys first. Impacts retain their original FP16 bits. Nonnegative
FP32 accumulation in ascending key order. Each query visits every posting
for every active key once. Same total order: score descending, ID ascending.

1. Flat: unchanged L2.43b postings, uint32 IDs, FP16, nth_element + sort.
2. Heap: same layout, replace full permutation selection by a linear scan
   with a bounded heap of 100. Compare against this faster-selection
   control even if Flat turns out slower.
3. Tile32: walk 16,384-document tiles (64 KiB of contiguous FP32 scores)
   with absolute 32-bit IDs, no pruning. Select via the same heap.
4. Tile16, sole candidate: same traversal as Tile32, but use a 16-bit
   unsigned local ID and add the tile base. Same FP16 impacts.

Tiles use one directory row of T+1 uint32 offsets per key, T the ceiling
of documents / 16,384. No other directory, global IDs or duplicate postings
at serving. Measure real serialized arrays including all directory bytes,
not Python memory, model, vocabulary, WAL, metadata or database size.
For P postings, V keys the change in bytes is −2P + 4(VT − 1).
Also report logical bytes of touched payload and offset arrays; these
are not hardware counters. This is a full score vector benchmark, not
a proposal to reduce scratch space or DF-work.

## Single CPU audit

Run on Rio, one fixed core (15), no GPU, one thread. Compile both kernels
together with L2.43b switches. Verify the four layouts by constructing
and checking all tile ranges, posting identity, FP16 representation,
and by comparing **every** FP32 score bit and ordered top 100 for **every**
question across arms. Validate against an independent FP64 sparse reference
and a full sort on the first 32. Test exact tile boundaries, last partial
tile, empty lists, ties and shifts before using real inputs. Fail closed.
Do not use readout questions to validate performance.

Warm all arms on the first 16 questions. For each question time each
arm once in balanced order, rotating the sequence (0,1,3,2) by adding
question ordinal modulo four. Include zeroing, accumulation, selection
and ordering. Exclude encoding, index construction, transfers, Python,
verification, IO and network. Retain outliers. Report mean, p50, p95,
and paired 95% bootstrap intervals for changes of mean and p95 ratios
(4,096 draws over questions, seed 26701). These intervals do not measure
across-run or hardware uncertainty. Disclose concurrent encoder load.
Report term visits, nonzeros, wall time and index bytes. A smaller kernel
candidate requires at least 25% fewer array bytes, identical scores,
unchanged DF-work, and upper bounds at or below 1 for both time ratios
vs both Flat and Heap. Only attribute *additional speed* to short IDs
if both bounds are below 1 vs Tile32 too. No tuning tile sizes or
switching candidates. A pass supports another independent, isolated cost
test, not release, quality, matched-recall, or strong dense claims.

This read-only analysis runs independently of GPU execution, with
an exclusive audit guard, private temporary build files and a unique
log. Never write a GPU job or change the research queue. No external
tracking uploads if internal ClearML is unavailable.
