# Benchmark Data Layout

This directory is organized into three groups.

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
rather than the main ship criterion:

- `scifact-ids-spotcheck-2026-03-21.json`
- `scifact-text-spotcheck-2026-03-21.json`
- `scifact-upstream-spotcheck-2026-03-21.json`

These files explain same-machine behavior on BEIR `scifact` and help
separate "meets public target" from "matches pure upstream locally".

## `archive/`

These files are historical references kept only when they still provide
useful context:

- `official-beir-ids-legacy-2026-03-20.json`

This archived file is no longer part of the current project-status
story. It is retained only as historical provenance for the earlier
benchmark harness and earlier full-suite runs.
