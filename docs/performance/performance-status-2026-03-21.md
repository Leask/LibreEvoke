# psql_bm25s Performance Status

Date: 2026-03-21

Primary raw data:

- `benchmarks/canonical/official-beir-ids-current-2026-03-21.json`
- `benchmarks/canonical/official-beir-text-current-2026-03-21.json`
- `benchmarks/diagnostics/official-beir-local-upstream-current-2026-03-21.json`
- `benchmarks/diagnostics/official-beir-local-machine-comparison-current-2026-03-21.json`

Primary report:

- `docs/performance/local-machine-comparison-2026-03-21.md`

This status page is now intentionally short. The project currently cares
about two questions only:

1. Does `psql_bm25s` beat the published upstream `bm25s` benchmark
   reference?
2. On the same machine, how close is `psql_bm25s` to local upstream
   `bm25s`?

## Current Status

| Path | Above official baseline | At or above local upstream | Min vs local upstream | Median vs local upstream | Max vs local upstream |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ids` | `15/15` | `8/15` | `0.29x` | `1.88x` | `4.46x` |
| `text[]` | `15/15` | `8/15` | `0.37x` | `1.33x` | `3.66x` |

## What This Means

- The public target is fully met.
- Same-machine parity is only partial, not universal.
- `ids` is still the strongest query path.
- `text[]` is production-viable, but still carries a larger integration
  tax than `ids`.

## Main Reading

Use the main report for the actual dataset-by-dataset table:

- `docs/performance/local-machine-comparison-2026-03-21.md`

That report shows, in one horizontal table:

- `bm25s` official published QPS
- `bm25s` local QPS
- `psql_bm25s ids` QPS
- `psql_bm25s text[]` QPS
- ratio columns only for `psql_bm25s / local bm25s`

## Recommendation

- If the question is "are we fast enough relative to published
  upstream?", the answer is yes.
- If the question is "have we fully removed local PostgreSQL overhead?",
  the answer is no.
- If throughput matters most, use `int4[]` plus
  `psql_bm25s_search_ids_result(...)`.
