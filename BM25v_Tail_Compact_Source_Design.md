# BM25v Tail-Compact Field/Term Source Design

Status: design candidate

Branch: `bm25v`

## Problem

The existing source-aware scheduler is exact, but remaining SciDocs pressure
queries still spend work proving that a deeper BM25 tail cannot beat the
current fused top-k threshold.

Two existing metadata paths were tested:

- global BM25 source order;
- query-active `BM25VC1` field/term stream.

The global BM25 source order is safe but broad. The query-active stream is
also too broad when used directly: on SciDocs10k q11/q14/q20, forced
`BM25VC1` stream prefetch hits the 4096-row diagnostic cap while the actual
BM25 proof tail is only 20 to 45 rows.

However, actual tail-row telemetry shows a narrower signal. When the scheduler
already knows the threatened tail rows, the compact field/term prototype
reports read-gain on q11 and q20:

| Query | Tail rows | Compact read estimate | Read gain |
| ---: | ---: | ---: | ---: |
| 11 | 45 | 21 | 2.24x |
| 14 | 20 | 0 | 0.00x |
| 20 | 32 | 23 | 1.57x |

This means broad query-label streams are not enough, but a tail-aware compact
layout may reduce the cost of proving BM25 tails.

## Design Principle

The next source must be tail-aware, not only query-label-aware.

The scheduler should first identify a threatened BM25 source window using the
current safe global order. The tail-compact source can then help prove or
materialize that specific window with fewer scattered reads.

It must not replace the global BM25 source order as a correctness certificate
until its bound is proven conservative.

## Proposed Section: `BM25VT1`

`BM25VT1` is a candidate immutable generation section for compact field/term
tail proof support.

It is query-independent and generation-owned.

It should store enough information to map a small BM25 tail window and a query
label set to compact row payload reads:

- field/term label dictionary;
- label-to-tail-block directory;
- compact block descriptors sorted by BM25 row order or by local lexical upper;
- row bitmap inside each compact block;
- optional per-row lexical upper or local BM25 contribution upper;
- payload offsets for vector-upper data or row ids that still need vector
  upper lookup.

The first version should not store query-specific scores. It should only store
query-independent metadata needed to reduce reads and bound checks.

## Candidate Query Flow

1. Run the current source-aware seed.
2. If the current top-k signature needs a deeper BM25 tail proof, identify the
   threatened BM25 tail window.
3. Ask `BM25VT1` for a compact projection of that specific tail window under
   the current query label set.
4. If the compact projection is smaller than the current scattered row-upper
   path, use it to batch vector-upper reads or row checks.
5. If the projection is missing, too broad, or not conservative, fall back to
   the current global BM25 tail proof.

## Exactness Boundary

`BM25VT1` may be used for:

- batched vector-upper lookup for known tail rows;
- ordering known tail rows by tighter label-local lexical upper;
- reducing scattered row reads during tail proof.

`BM25VT1` must not be used for:

- dropping a BM25 tail row without a conservative upper bound;
- replacing global BM25 order when the source cannot prove order coverage;
- approximate early stop in exact/full-oracle guard runs.

## Acceptance Gate

The first prototype must prove:

- exact/full-oracle exact on SciDocs10k q11/q14/q20;
- no increase in exact score evaluations;
- reduced tail proof read work on q11 and q20;
- no material regression on q14, where compact telemetry currently has no
  read-gain signal;
- no Quora q15/q21/q24 non-interference regression.

The first implementation target is diagnostic, not production default.

## Current Decision

Do not integrate broad `BM25VC1` stream prefetch into the scheduler.

Proceed to a `BM25VT1`-style tail-compact diagnostic prototype if the next
development stage continues BM25v physical-source work.
