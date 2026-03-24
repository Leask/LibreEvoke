# Benchmark Data Layout

This directory is organized into three groups.

Quick links:

- [canonical/](canonical/)
- [diagnostics/](diagnostics/)
- [archive/](archive/)

## `canonical/`

These are the benchmark raw data files that should be treated as the
current project reference:

- `official-beir-ids-current-2026-03-21.json`
  Current official upstream-aligned BEIR run on `localhost` for the
  `ids` path, using the lower-overhead result API. This file now
  contains a complete `15/15` official-subset result set.
- `official-beir-text-current-2026-03-21.json`
  Current official upstream-aligned BEIR run on `localhost` for the
  `text[]` path. This file also contains a complete `15/15`
  official-subset result set.

## `diagnostics/`

These files are still useful, but they are diagnostic spot-checks
and same-machine analysis artifacts rather than the main ship criterion:

- `official-beir-local-upstream-current-2026-03-21.json`
  Full local rerun of upstream `bm25s` on the official 15-dataset BEIR
  subset list. This is the main same-machine upstream reference.
- `official-beir-local-machine-comparison-current-2026-03-21.json`
  Merged same-machine comparison file combining local upstream,
  canonical `ids`, and canonical `text[]` results.
- `pg-bm25s-focused-comparison-2026-03-21.json`
  Focused same-machine PostgreSQL-native `pg_bm25s` benchmark set on the
  subset that completed cleanly and remained practical to compare on
  localhost.
- `pg-extension-focused-comparison-current-2026-03-21.json`
  Merged implementation-comparison file combining local upstream,
  canonical `ids`, canonical `text[]`, and focused `pg_bm25s` results.
- `native-orderby-focus-topk1000-2026-03-21.json`
  Focused localhost benchmark comparing the native `<=>` ordered-scan
  path with the existing `_result(...)` APIs at `top_k = 1000`.
- `native-orderby-focus-topk10-2026-03-21.json`
  Focused localhost benchmark comparing the same paths at `top_k = 10`
  to show how the ordered-scan overhead behaves at smaller limits.

- `scifact-ids-spotcheck-2026-03-21.json`
- `scifact-text-spotcheck-2026-03-21.json`
- `scifact-upstream-spotcheck-2026-03-21.json`

The full local-machine files are now the preferred reference when the
question is "how close are we to local upstream?". The older `scifact`
spot-checks are kept as supporting diagnostics only.

## `archive/`

These files are historical references kept only when they still provide
useful context:

- `official-beir-ids-legacy-2026-03-20.json`

This archived file is no longer part of the current project-status
story. It is retained only as historical provenance for the earlier
benchmark harness and earlier full-suite runs.
