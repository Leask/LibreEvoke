# BM25v Productization Readiness

Generated at: `2026-05-23T02:07:03+00:00`

## Decision

BM25v Source-Union V0 is ready for the next engineering step: drafting the
experimental user-facing SQL/API shape. It is still not a stable public feature.

The current gate says:

- Source-Union V0 C/SQL wrapper parity is stable on q100 and q300.
- Immutable generation storage safety smoke passes locally.
- Existing BM25 main paths do not show a repeatable regression against
  `origin/main`.
- A small local `USING bm25v` user-table smoke passes with the current installed
  branch.

The next phase should focus on a minimal experimental API and documentation,
not more deep-fusion research.

## Source-Union V0 Wrapper Gate

Artifacts:

- `docs/performance/data/diagnostics/bm25v-source-union-v0-wrapper-parity-q100-current.json`
- `docs/performance/data/diagnostics/bm25v-source-union-v0-wrapper-parity-q300-current.json`
- `BM25v_Source_Union_V0_Wrapper_Q100_Report.md`
- `BM25v_Source_Union_V0_Wrapper_Q300_Report.md`

Summary:

| Gate | Queries | Failures | C/Python set overlap | C/exact set overlap | Mean C candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| q100 | 1342 | 0 | 1.000000 | 1.000000 | 334.030551 |
| q300 | 3742 | 0 | 1.000000 | 1.000000 | 336.157670 |

Strict row order is retained as tie telemetry. The productization gate is
top-k doc-set parity because equal float32 scores can produce harmless ordering
differences.

## Storage Safety Gate

Validated commands:

```bash
python3 scripts/test_bm25v_postgres_index_relation.py \
  --admin-dsn dbname=postgres
python3 scripts/test_bm25v_postgres_index_relation_crash.py \
  --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config
python3 scripts/test_bm25v_postgres_generation_mvcc.py \
  --admin-dsn dbname=postgres
python3 scripts/test_bm25v_postgres_generation_crash.py \
  --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config
```

Covered behavior:

- rollback publish remains invisible;
- old reader sees the old generation after a new generation commits;
- new reader sees the new generation;
- compaction does not reclaim pages while an old reader pins the previous
  generation;
- compaction reclaims pages after the old reader releases its snapshot;
- crash before publish commit preserves the previous generation;
- crash after publish commit preserves the new generation;
- committed compaction survives restart.

## BM25 Main-Path Regression Gate

Artifact:

- `docs/performance/data/diagnostics/bm25v-main-vs-branch-bm25-regression-nfcorpus-10run-current.json`

Profile:

- dataset: `nfcorpus`
- paths: `psql_bm25s_ids`, `psql_bm25s_text`
- top-k: `1000`
- repeats: `10`
- baseline: `origin/main` at `ba1dcb526fd3`
- candidate: `HEAD` at `12e6b21b6e45`

Summary:

| Path | Metric | Main mean | Branch mean | Mean delta | Median delta |
| --- | --- | ---: | ---: | ---: | ---: |
| `psql_bm25s_ids` | query qps | 3178.615 | 3317.539 | +4.37% | +5.16% |
| `psql_bm25s_ids` | query avg ms | 0.315 | 0.302 | -4.25% | -4.93% |
| `psql_bm25s_ids` | build ms | 187.836 | 144.083 | -23.29% | -16.09% |
| `psql_bm25s_text` | query qps | 3040.401 | 3001.080 | -1.29% | +0.70% |
| `psql_bm25s_text` | query avg ms | 0.329 | 0.334 | +1.54% | -0.66% |
| `psql_bm25s_text` | build ms | 174.488 | 140.693 | -19.37% | -5.74% |

Interpretation:

- `psql_bm25s_ids` is safely non-regressed in this run.
- `psql_bm25s_text` mean QPS is down by `1.29%`, while median QPS is up by
  `0.70%`; this is within local noise and not a repeatable regression signal.
- Build times are not slower on either path.

## Local User-Table Smoke

Validated command:

```bash
python3 scripts/test_bm25v_postgres_index_relation.py \
  --admin-dsn 'dbname=postgres user=leask'
```

This smoke creates a local table, creates `USING bm25v(segment)`, publishes
generation bytes into the PostgreSQL-owned index relation, and verifies the
experimental `psql_bm25s_bm25v_query(...)` / explain wrapper against the
diagnostic source-union path.

## Remaining Productization Work

The next phase should implement only the minimal experimental user surface:

1. Define the narrow `CREATE INDEX USING bm25v` story around the existing
   generation-owned segment path.
2. Define one weighted query function and one explain/inspect path.
3. Document the feature as experimental/internal-first.
4. Keep Source-Union V0 as the default implementation.
5. Keep field/term frontier and deep-fusion knobs research-only.

Do not expose scheduler constants, field/term frontier variants, or VU4/VU5
selection knobs in the public API.
