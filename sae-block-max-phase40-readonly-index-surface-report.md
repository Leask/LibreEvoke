# SAE Block-Max Phase 4.0-4.2 Read-Only Index Surface Report

Date: 2026-05-12

## Purpose

Phase 4 keeps the native SAE block-max line read-only. The goal is to make the
PostgreSQL resident generation path feel like a future native index without
adding mutable delta overlay, background maintenance, or access-method write
paths too early.

The three implemented steps are:

1. stable resident generation management API;
2. block-bound selectivity sweep for physical-layout decisions;
3. read-only index-facade query function over resident generations.

## Resident Generation API

The resident table contract is now created and managed through experimental C
helpers:

```sql
SELECT psql_bm25s_sae_generation_create_table('schema_name', 'sae_generations');

SELECT psql_bm25s_sae_generation_upsert(
    'schema_name.sae_generations'::regclass,
    'generation-or-index-id',
    generation_bytes,
    '{"layout": "sae_overlap_greedy"}'::jsonb
);

SELECT *
FROM psql_bm25s_sae_generation_list(
    'schema_name.sae_generations'::regclass
);

SELECT psql_bm25s_sae_generation_delete(
    'schema_name.sae_generations'::regclass,
    'generation-or-index-id'
);
```

The table contract remains intentionally small:

```sql
generation_id text PRIMARY KEY,
generation bytea NOT NULL,
metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
created_at timestamptz NOT NULL DEFAULT now()
```

The C helpers use `regclass` for already-created generation tables wherever a
table reference is needed. This keeps dynamic SQL table naming narrow and makes
call sites closer to a future relation-backed index surface.

## Read-Only Index Facade

Phase 4.2 adds a semantic facade over the by-id resident generation query:

```sql
SELECT *
FROM psql_bm25s_sae_readonly_index_query(
    'schema_name.sae_generations'::regclass,
    'index-id',
    ARRAY[1, 2, 3]::int4[],
    ARRAY[0.8, 0.6, 0.4]::real[],
    100,
    NULL::tid[]
);
```

It currently calls the same C traversal as
`psql_bm25s_sae_block_max_query_generation_by_id(...)`. The difference is the
API intent: callers pass an `index_id`, not a raw payload, and PostgreSQL
returns TID, score, rank, and traversal diagnostics. That is the minimum shape
needed before a future access method can hide the resident generation table.

## Selectivity Sweep

The new script is:

```text
scripts/research_sae_bound_selectivity_sweep.py
```

It fixes the resident PostgreSQL facade path and changes only physical layout
parameters. The first sweep covered:

```text
datasets: scifact, scidocs, nfcorpus, arguana, fiqa
layouts: sae_overlap_greedy, sae_signature
micro_block_sizes: 2, 4
score_mode: normalized_idf_dot
top_k: 100
```

Results:

| Dataset | Layout | Micro block | Exact | Query ms | Opened docs | Opened ratio | P95 opened | Payload KB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scifact` | `sae_overlap_greedy` | 2 | 100/100 | 2.195 | 437.74 | 0.219 | 562.00 | 1111.6 |
| `scifact` | `sae_overlap_greedy` | 4 | 100/100 | 2.506 | 1216.80 | 0.608 | 1484.00 | 1048.8 |
| `scifact` | `sae_signature` | 2 | 100/100 | 2.097 | 504.42 | 0.252 | 652.00 | 1144.0 |
| `scifact` | `sae_signature` | 4 | 100/100 | 3.080 | 1488.36 | 0.744 | 1736.00 | 1101.5 |
| `scidocs` | `sae_overlap_greedy` | 2 | 100/100 | 2.073 | 420.00 | 0.210 | 536.00 | 1124.1 |
| `scidocs` | `sae_overlap_greedy` | 4 | 100/100 | 2.557 | 1207.32 | 0.604 | 1452.00 | 1064.6 |
| `scidocs` | `sae_signature` | 2 | 100/100 | 3.227 | 480.08 | 0.240 | 608.00 | 1152.3 |
| `scidocs` | `sae_signature` | 4 | 100/100 | 2.745 | 1479.64 | 0.740 | 1716.00 | 1114.6 |
| `nfcorpus` | `sae_overlap_greedy` | 2 | 100/100 | 2.064 | 365.13 | 0.177 | 440.00 | 1124.5 |
| `nfcorpus` | `sae_overlap_greedy` | 4 | 100/100 | 2.429 | 1053.85 | 0.511 | 1284.00 | 1051.3 |
| `nfcorpus` | `sae_signature` | 2 | 100/100 | 2.089 | 434.30 | 0.211 | 545.00 | 1159.6 |
| `nfcorpus` | `sae_signature` | 4 | 100/100 | 2.553 | 1348.19 | 0.654 | 1555.00 | 1108.4 |
| `arguana` | `sae_overlap_greedy` | 2 | 100/100 | 2.316 | 305.42 | 0.153 | 400.00 | 1089.6 |
| `arguana` | `sae_overlap_greedy` | 4 | 100/100 | 2.396 | 863.96 | 0.432 | 1092.00 | 1014.9 |
| `arguana` | `sae_signature` | 2 | 100/100 | 2.439 | 372.54 | 0.186 | 470.00 | 1127.3 |
| `arguana` | `sae_signature` | 4 | 100/100 | 2.638 | 1174.36 | 0.587 | 1456.00 | 1076.3 |
| `fiqa` | `sae_overlap_greedy` | 2 | 100/100 | 7.966 | 362.46 | 0.181 | 464.00 | 1124.8 |
| `fiqa` | `sae_overlap_greedy` | 4 | 100/100 | 2.712 | 1014.56 | 0.507 | 1360.00 | 1066.6 |
| `fiqa` | `sae_signature` | 2 | 100/100 | 2.528 | 411.26 | 0.206 | 548.00 | 1152.0 |
| `fiqa` | `sae_signature` | 4 | 100/100 | 2.744 | 1282.52 | 0.641 | 1588.00 | 1116.8 |

The timing column is useful for smoke-level regression only. The selectivity
signal is the important result here: `sae_overlap_greedy` with
`micro_block_size = 2` remains the best current physical default on every
dataset in this sweep.

## Decision

The current read-only default remains:

```text
generation format: SBMXM001
layout: sae_overlap_greedy
micro_block_size: 2
score_mode: normalized_idf_dot
query API: psql_bm25s_sae_readonly_index_query(...)
```

Do not move to mutable delta overlay yet. The next meaningful bottleneck is
still upper-bound selectivity: even the best layout opens about `15-22%` of
documents on these 2k-document slices.

## Verification

Commands run:

```bash
python3 -m py_compile scripts/test_research_sae_resident_generation_pg.py scripts/research_sae_resident_generation_benchmark.py scripts/research_sae_bound_selectivity_sweep.py scripts/test_research_sae_block_max_pg_generation.py
make -B PG_CONFIG=/opt/homebrew/Cellar/postgresql@18/18.3/bin/pg_config PG_SYSROOT=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
python3 scripts/test_research_sae_resident_generation_pg.py --temp-postgres --library ./psql_bm25s.dylib
python3 scripts/test_research_sae_block_max_pg_generation.py --temp-postgres --library ./psql_bm25s.dylib
python3 scripts/test_research_sae_packed_microblock_pg_generation.py --temp-postgres --library ./psql_bm25s.dylib
python3 scripts/test_research_sae_packed_microblock_reader.py
python3 scripts/research_sae_bound_selectivity_sweep.py --temp-postgres --library ./psql_bm25s.dylib --datasets scifact scidocs nfcorpus arguana fiqa --layouts sae_overlap_greedy,sae_signature --micro-block-sizes 2,4 --output-dir results/sae/phase40/bound-selectivity
```
