# L3.0: how much historical product exposure can actually be vetoed?

[Source review](../l3-0-product-sources.zh.md) · [Acceptance](l2-series.md)

Before loading any candidate collection, test a particular shortcut:
does retaining just the three fresh TRAIN inventories and the two
balanced bank subsets cover the older graph and discarded bank rows?
Reject if *any* historical question, product, or proxy family is
missing. No significance test for a census. This is a conservative
identity veto, never an admission test or a retrieval result.

## Input boundary

Use only the immutable, already exposed TRAIN identity artifacts below,
with the exact SHA256 pins in the [reader](../../../../scripts/l3_product_exposure.py).
Require their pinned receipts to agree on the ESCI source, and match
the US bank order to the existing global component certificate.
No raw parquet, ratings, scores, model, text extraction, panel files,
or new data. No reading L1.22, WANDS or any held-out material.

- [L1.200](../l1-200-locales.zh.md) ES/JP common exposure graphs:
  count all endpoint queries and shared items, not only selected pairs.
- [L1.244](../l1-244-freshslates.zh.md) identity-only lists: include
  every accepted row, also the proxy families reserved against the old
  graph. Match the excluded query set exactly. Every shared item family
  must be reserved. Reservations are not proof of individual exposure.
- [L1.131](../l1-131-banks.zh.md) US original A and B, including
  everything not kept by [L1.254](../l1-254-bankclosure.zh.md).
  Inspect the latter's family and selection arrays, check the indexed
  order and report incremental components separately from record counts.
- [L2.37a](../l2-37a-supply.zh.md) all US identity rows, including
  the already exposed readout. No inference that a reserved or
  inventoried example was used in gradient updates.

## Counting and use

Count distinct IDs at each nested scope. Keep the query and product
namespaces separate. Preserve the original product ID across locales.
Only compare numeric component roots within this exact ordered catalog
and the L1.200/L1.254 three-market rule. Those proxy families are
connected components of title variants, not product labels or
stable catalog keys. Do not recompute roots on a subset. Also report
coverage of normalized query keys, and how many components have no
individual product in these exact manifests.

Only a positive hit vetoes use as fresh evidence. Absence, missing text
and an incompatible namespace cannot clear a source. Never use this
audit to prune a retrieval corpus or change individual relevance grades.
First check synthetic alias, prefix, reserved-only and malformed cases.
On Rio one low-priority CPU, offline, hashes before decoding, in-memory
only. Keep only counts, code and reproduction fingerprints in the repo.
Check total unions independently, preserve failed attempts. Do not wait
for or acquire a GPU or write under any existing run.
