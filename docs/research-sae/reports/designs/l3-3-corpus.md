# L3.3: frozen T2 document stream, not a development readout

2026-12-29 UTC. After [step control](../l3-2-policy.zh.md), return to
[the original contract](l3-1-first.md) rather than inventing another
slate. This lock is only for the shared document cache. No query scoring,
judgments, hidden pair markers, roles, training, mining or corpus-dependent
fitting. No scoring either unseen panel until the **separate** readout lock
(arms, controls, budgets, all strong references and uncertainty) is in place.

## Identity and reuse

1. Same TRAIN collection and PID order as ta3103, all 2,303,643 rows,
   including aliases and documents without judgments. Validate source
   digest, header, size and ordinal order before use. Recheck at end.
2. Same pinned mSlideOn ef801602 and code, actual document prompt and
   truncation, SDPA eval, seed 31011, no TF32. Reuse the exact frozen
   batch operation from tb3101, up to eight rows, stable D192 including
   ties before removing zeros. No approximation, centering, quantizer,
   length-dependent selection or alteration of lexical statistics.
3. Reuse all 1,280 prior document codes by exact role-marked token bytes
   from the pinned first 256 inputs; no pair signs or role file. Distinguish
   multiple corpus positions from one encoder input. Reject conflicting
   prior codes. Check the original digest and prefix separately. Batch
   remaining rows in ordinal order within 2,048-row blocks. Do not restart
   successful jobs or re-encode a verified block. A future resume must
   authenticate the immutable prefix and its input identities before use.
4. Give each corpus position a row. Canonical CSR: int32 offsets, uint16
   atom IDs, positive exact FP16 weights. Check lengths, increasing support,
   ranges and bitwise readback before publishing a shard hash. Include
   ordered token fingerprints, count, positional bounds, cache hits and
   budget stats. A partial shard without a terminal is not admissible.

## Scale decision before GPU work

Pilot the first 2,048 rows, checking the tokenizer witness on the first
32 and every cache match. Reject an empty document, empty representation,
bad alias, source drift, inconsistent ordering, wrong model or unstable
resources. Require a clean exit, independent readback and all unit tests.
Forecast full cost from measured encode throughput, excluding one-time
preflight, with 35% headroom. Do not extrapolate to product speed.
Only extend if this projection fits 36 GPU hours, retained shards <3 GiB,
no unexpected job, and sufficient memory. Otherwise review bottleneck.
Any extension reuses the pilot; check every shard, admission counters, and
all 1,280 prior bindings by the end. No score from this pilot.

Rio only, one idle CPU pinned nice 15, shared L2/gpu0.lock held by supervisor
and child, GPU0 RTX 3090 exclusively when idle, >=21 GiB device memory
available before loading. At least 16 GiB RAM and disk free. Max 10 GiB
peak process RSS and 20 GiB CUDA allocation. Pilot <900 CPU and 1,200
wall seconds. Full extension subject to separate terminal and budget,
hard cap 36 hours including pilot. Check manual stops and contention,
preserve all failures. ClearML preflight, local offline receipts when
unavailable. Large arrays on Rio only, no paid or online retrieval services.
