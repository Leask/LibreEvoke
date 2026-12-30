# L3.0e: teacher input capacity, before any T2 inference

Locked 2026-12-29 UTC. Parent [f3001](../l3-0-census.zh.md), receipt
`2a0460db1ab2294e5c201331ec53d3c5b7ee5785fa2ca18a54844ac269f1dc62`.
Do not change or use Bengali production of d8803/d8804, model selection,
mixed files, held-out data, embeddings, real scores, training or inference.
This is a supply-side CPU feasibility experiment on TRAIN and its common
corpus, not authorization for a T2 dense run. No new GPU work.

## Question and falsifier

Can sorting four-row padded batches by true token length instead of Unicode
length, **inside each 512-row shard**, recover at least 10% of padded document
positions without changing the teacher text? This is a necessary engineering
screen, not a latency prediction. If below the threshold, do not pursue a
batch reordering branch at this scale. If above it, require a later supervised
timing and numeric drift control before changing anything. Shard membership,
count, baseline order, text and the full competitor universe are fixed.
Report queries separately, not as votes. Never transpose this throughput to
Bengali or vice versa.

## Protocol

- Original stripped T2 TRAIN query text, in qrel insertion order, and original
  stripped collection text in file order. First 768 Unicode characters.
  Validate file hashes, sizes, order and f3001 components before any probe.
  Count distinct SHA256 keys per role before and after trimming boundary
  whitespace and how many keys touch multiple f3001 roots. No physical
  deduplication. These are collision screens, not proof of equal token IDs.
  No change to the graph or dropping IDs.
- Audit all prefixes for the pinned tokenizer's added symbols and processor
  media placeholders. If present, report counts and withhold that input from
  the ordinary processor; never substitute a row or certify unrestricted use.
- Each role: 16 complete shards, indices floor((2i+1) floor(N/512)/32)
  for i=0..15. Process nested 32, 256, 8192 positions; only the last
  measures matching complete-shard behavior. Include every ID in those
  windows, not the deduplicated encoder stream. No use of labels to sample.
- Use the pinned offline L1 9B processor per raw prefix. A synthetic-only
  probe showed a leading newline and end whitespace trimming. Compare
  **every** input ID to an independent tokenizer.json render:
  LF + '<|im_start|>user' + LF + prefix.strip() + '<|im_end|>' + LF +
  '<embedding>'. Record mismatch counts; official lengths are authoritative.
  Reject any claim of render equivalence if even one differs. Check mask,
  position shape and terminal token. No raw text, IDs or token arrays in output.
- Report input marginal lengths (nearest rank p50, p90, p95 and max), padded
  positions and padded squared lengths (not actual FLOPs), original order
  control, stable character sort, stable token sort, and best-case zero padding.
  Report shard dispersion. Missing sampled rows or failed checks preclude a pass.
- Single idle-affinity CPU under the original Rio L3 supply lock, CUDA hidden,
  no model weights, network or generation, isolated private caches. Stop on
  path, hash, control, memory or runtime errors. Budget 360 s child, peak RSS
  below 6 GiB, at least 16 GiB free memory and storage. Keep failure evidence.
  Store aggregate-only offline receipts. This task is not model training.
- Separate space accounting: FP64 score materialization costs 8QM, retained
  FP32 document embeddings 4Md, d=4096. Locked full TRAIN population 258,042;
  56,789 graded triads only a diagnostic subset. Neither is a confirmation set.
