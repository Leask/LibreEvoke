# L2.67b: small-corpus control and nonadjacent scoring

[L2.67 protocol](l2-67-tile.md) · [FiQA identities](../l2-39a-marginal.zh.md) · [Series](l2-series.md)

k6701 passed the engineering gate on 403,666 documents under concurrent
GPU load. Two alternative explanations remain. Consecutively scoring
the same question can warm the next layout. Also, if all document IDs
already fit in 16 bits, the small width may help but the extra tile
directory may be wasted. Resolve both *without* tuning any kernel. The
same host is still encoding on GPU; this is a dataset check, not an
isolated hardware replication.

Use only the frozen f3901 features and m3901 FIT row IDs, exactly 3,096
questions over 57,600 documents. No labels, holdout, source refresh,
new mining or model selection. D192 by the original stable cut of D384.
Original query semantic **Q64** plus *all* words at m3901 alpha. This is
not the smaller language-budget anchor from L2.43b. Validate identities
and actual array length. Reuse the unchanged L2.67 native implementation,
fixed width 16,384, and its exact storage accounting. One additional
control **Direct16**: an unblocked 16-bit ID and ordinary directory, same
heap, valid only up through 65,536 rows. Use only when every ID fits.

Warm all methods on 16 questions, then run five sweeps in identical
question order. For query i in sweep s use method (i+s) mod 5 in
Flat, Heap, Tile32, Tile16, Direct16 order. Exactly one observation per
method and question. Thus the other four queries at adjacent positions
do not reuse this question. Each arm sees every question once, not
five independent observations. Hash the complete score bits and top-100
IDs for **every** query and compare across all sweeps. Independently
verify order, finiteness and FP64 scores for the first 32.
Summarize all samples and use paired bootstrap as before, 4,096 draws,
seed 26702. Compare Tile16 and Direct16 against Heap and each other.
Require the same gate (size <=75%, upper bounds of mean and p95 ratios
<=1 vs Flat and Heap, full agreement and unchanged visits) per design.
Adopt a speed advantage between the two short encodings only if both
upper bounds are <1 for that comparison. Otherwise distinguish
space-only benefit from evidence of faster search. No threshold or
width fitting; report all arms regardless. This is not an evaluation
of relevance, a product index, latency including encoding, or ANN.
