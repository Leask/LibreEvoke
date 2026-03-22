# PostgreSQL BM25 Extension Comparison

Source results JSON:

- `benchmarks/diagnostics/pg-extension-focused-comparison-current-2026-03-21.json`

This report compares the two PostgreSQL extension implementations
on the same localhost machine and the same tokenized BEIR corpus.
The public upstream `bm25s` numbers are listed only as context.

## Scope

- host: `localhost`
- benchmark set: focused same-machine subset with completed
  `pg_bm25s` PostgreSQL-native measurements
- top-k: `1000`
- local upstream path: Python `bm25s` on the same token stream
- `psql_bm25s ids`: `psql_bm25s_search_ids_result(...)`
- `psql_bm25s text[]`: `psql_bm25s_search_tokens_result(...)`
- `pg_bm25s`: `bm25s_search(...)` after `CREATE INDEX USING bm25s`
- `pg_bm25s` corpus/query text is pretokenized and space-joined so
  both PostgreSQL extensions receive the same normalized tokens

Completed comparison datasets:

- `arguana, fiqa, nfcorpus, scidocs, scifact, trec-covid, webis-touche2020`

## Query Summary

`min`, `median`, and `max` below are per-dataset ratios against
same-machine local upstream `bm25s`.

| Path | At or above local upstream | Min vs local upstream | Median vs local upstream | Max vs local upstream |
| --- | ---: | ---: | ---: | ---: |
| `psql_bm25s ids` | `0/7` | `0.29x` | `0.48x` | `0.98x` |
| `psql_bm25s text[]` | `0/7` | `0.37x` | `0.58x` | `0.79x` |
| `pg_bm25s` | `0/7` | `0.00x` | `0.01x` | `0.15x` |

## Index Build Summary

`build` means index construction time only.

| Path | Total build vs local upstream |
| --- | ---: |
| `psql_bm25s ids` | `0.47x` |
| `psql_bm25s text[]` | `0.49x` |
| `pg_bm25s` | `27.11x` |

## Dataset Table

| Dataset | Docs | Queries | `bm25s` official QPS | `bm25s` local QPS | `psql_bm25s ids` QPS | `ids / local` | `psql_bm25s text[]` QPS | `text[] / local` | `pg_bm25s` QPS | `pg_bm25s / local` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arguana` | 8,674 | 1,406 | 573.91 | 1513.39 | 1115.73 | 0.74x | 602.43 | 0.40x | 19.05 | 0.01x |
| `fiqa` | 57,638 | 648 | 717.78 | 1280.28 | 1102.06 | 0.86x | 794.43 | 0.62x | 7.55 | 0.01x |
| `nfcorpus` | 3,633 | 323 | 1196.16 | 4953.49 | 4878.90 | 0.98x | 1834.45 | 0.37x | 748.95 | 0.15x |
| `scidocs` | 25,657 | 1,000 | 767.05 | 2180.66 | 1054.34 | 0.48x | 1728.96 | 0.79x | 28.03 | 0.01x |
| `scifact` | 5,183 | 300 | 1317.12 | 3661.23 | 1746.35 | 0.48x | 2795.01 | 0.76x | 120.84 | 0.03x |
| `trec-covid` | 171,332 | 50 | 85.64 | 491.49 | 188.37 | 0.38x | 287.02 | 0.58x | 2.42 | 0.00x |
| `webis-touche2020` | 382,545 | 49 | 60.59 | 352.43 | 103.15 | 0.29x | 157.71 | 0.45x | 1.48 | 0.00x |

## Readout

- Use this table for the implementation comparison. The only
  ratios that matter here are against same-machine local
  upstream `bm25s`.
- The public upstream QPS column is context only. It is not used
  for the speedup ratios in this report.
- `psql_bm25s ids` remains the strongest path when raw throughput
  matters.
- `psql_bm25s text[]` is the closer apples-to-apples comparison
  against `pg_bm25s`, because both operate on token strings inside
  PostgreSQL rather than integer token IDs.
- `pg_bm25s` here is measured through its database-native path,
  not as a Python library. Any remaining gap is therefore part of
  the real extension behavior seen by PostgreSQL users.

## Large-Set Note

The following official BEIR datasets are omitted from the direct
comparison table because `pg_bm25s` native build was not
practically comparable on localhost:

- `climate-fever, cqadupstack, dbpedia-entity, fever, hotpotqa, msmarco, nq, quora`
- The clearest example was `climate-fever`, where native
  `CREATE INDEX USING bm25s` remained active for roughly
  15 minutes before it was stopped.
