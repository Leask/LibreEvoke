# L3.0: keep a full-corpus reader behind the compact training head

2026-12-29 UTC. Engineering check only. [Identity and roles](../l3-0-census.zh.md)
· [Loss](l3-0-slate.md) · [Lexical channel](l3-0-lex-score.md)
· [Tile16](l2-67-tile.md) · [Mixed](l2-78-mixed.md).

## Decision and scope

Do not re-benchmark Tile16 vs Mixed or adjust D192. The gap is between
compact training outputs and evaluation in a growing collection. L2's
fit path stacks all passage matrices; the CPU latency kernel uses FP32,
a bounded heap and an ID tie-break. Neither is the FP64, tie-aware L3
development protocol. A five-item loss cannot account for missing hits
or replacement rivals. Can we keep *all* corpus positions and use
neither a full document-major matrix nor a widened copy of all impacts?

Keep the original 16,384-document tile, 32,768 atoms and D192 cap.
Consume ordered, contiguous row shards exactly once, with at most
a tile of rows per shard. Require a nonempty strictly increasing
support per row and positive finite, exactly FP16-representable
weights. A row is a document ordinal, never a corpus PID. Store
only local uint16 IDs, FP16 weights and an int32 column directory
per tile for the semantic channel. Retain empty columns, spare codes,
aliases and the short last tile. A query may use up to 64 positive
atoms in canonical key order. Promote products to FP64 before
multiplication. Preserve addition order and append the original BM25
additions on the same population. Count all visits, including
repeated document IDs across keys and channels. No independent
shortlist, early exit or sparse zero padding. A corpus owner must
authenticate the source and bind identical PID order on both channels.
Sizes or a self-declared string alone do not establish that identity.

## Checks before use

- Invented data only for scoring. Reject gaps, overlap, reordering,
  truncation, bad budgets, bad precision, duplicate keys and invalid values.
  Check each coordinate, score, work count and graded measure against a
  separate full matrix or scalar implementation. Exercise a tie across
  a tile boundary, a lexical-only winner, unjudged rivals, sparse
  exclusions, extreme positive half values and a precision-sensitive tie.
- One real *document-only* round trip: pinned j6402 ANTIQUE answer
  shards, the same source already checked for [DF](../l3-0-df-sample.zh.md).
  No query shards, labels, text, dense arrays, mining, scoring or model.
  Check first 32 and 256 original rows on ingestion and every shard's
  SHA, offsets, dtype and row budget. Require 403,666 original positions
  and 72,568,343 postings. Reorder packed entries independently by
  (document, atom) without a sparse transpose; check the entire ordered
  stream of row lengths, keys, FP16 bits and every DF vs input.
  Record actual retained array bytes separately from process RSS.
  Refuse any difference. Target < 640 MiB resident index arrays and
  < 1.5 GiB process peak including validation. No claim vs a production
  representation or about query speed. Do not reuse this index across
  different models or collections.
- Rio offline under L3 supply.lock, one idle CPU nice 15, CUDA hidden,
  16 GiB minimum RAM and disk available, 4 GiB address space, 180 CPU
  seconds and 275 elapsed seconds. Stop on identity drift or busy locks.
  No raw blocks persisted. Retain aggregate evidence only. Do not rerun
  a successful audit to tune format, budget or speed.
- Before real retrieval, L2.88c terminal, slot checks, g3001, j3002,
  four supplements and review remain mandatory. Then lock actual
  models, training roles, seeds, corpus, workload, calibration, and
  resource budgets separately. The old 531 topics are not a selection
  panel. No changes to any frozen package or product source.
