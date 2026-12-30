# L2.88: full-corpus teacher reference, not student selection

[Decision](../l2-87-link.zh.md) · [Inventory](../l2-88a-inventory.json) · [Acceptance](l2-series.md)

**Development only.** Previously exposed Bengali FIT, original 531 topics
and 297,265 passages in j6611 order. Do not access any reserved queries,
new judgments or Hindi. Never evaluate additional sampled slates. No
gradients, weights, retrieval tuning, or use of dense vectors online.
This reference uses the actual frozen teacher, not necessarily the best
untruncated dense system. It cannot certify the series goal.

## Corpus and resources, fixed before new encoding

WeMM 9B as in t7011, same pinned loader and weights, Torch and Transformers
build, document input strip(title + newline + text)[:768] in Unicode
characters, batch four, FP32 unit vectors. There are 29,065 clipped
documents. The original 531 query vectors are already available.
Reuse all verified t7011 and w8501 document inputs, selecting the first
old slot for an identical input and mapping scores back to every ID.
Do not drop duplicate documents from the ranking. Verify input, corpus
order, lookup and first unseen indices against L2.88a. Generate exactly
279,210 new vectors in first-appearance order. Retain immutable offsets,
chunk hashes and slot map. Never overwrite, silently repair or restart.
Do not store text outside the input corpus.

Use one idle GPU0 under exclusive lock. Require 16 GiB free disk and
16 GiB available RAM preflight, 8 GiB headroom during capture, GPU
peak allocated <= 22 GiB. Repeat eight historical anchors, require
cosine >= .998. Stop on nonfinite outputs, insufficient resources,
write errors, failed replay, or a projected remaining encoding cost at
256 or 4,096 exceeding 18 hours. Check the first 32 then 256, then
512-row boundaries including 4,096, final partial block allowed.
First two novel items checked solo, same cosine floor. Measure wall time
with a monotonic clock. Stop at the next block if elapsed >= 18 hours.
A terminal encoding receipt is not an evaluation or an acceptance result.

## Fixed readout, after a complete capture

Report WeMM cosine, WeMM plus BM25, BM25, Semantic, frozen Hybrid and
the fixed L2.75 Token OOF (not a refit). Display L2.85 Band only as a
historical non-promoted reference. No winner selection. Map every unique
teacher input back to its IDs. Use float64 inner products on stored FP32
unit vectors without score rounding, including negative cosines; do
not use the sparse positive-score cutoff for dense. Match the sparse
side's binary gains and tie-averaged nDCG@10, R@100, judged coverage and
strict preference. Use all original queries, no imputed negative labels.
Check first 32 by a separate full sort and reproduce cached sparse outcomes.

Use the archived BM25 scores with their original positive factor.
For the secondary dense+BM25 reference only, equalize the root mean
square of within-query centered scores for the two channels on the
entire exposed development corpus without labels (a single ratio, not
a per-query coefficient). Freeze that ratio before reporting outcomes.
This is a calibration on the development distribution, not a tuned or
independent result. Use the same connected groups and 4096 paired draws
as L2.85. Report point estimates and paired differences, including
Token vs WeMM and vs Hybrid. Do not change the main dense comparison
if the secondary fusion wins or loses. No matched-cost claim from
encoding time or theoretical bytes. Measure deployment costs separately.
