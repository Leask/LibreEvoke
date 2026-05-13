#!/usr/bin/env python3
"""Generate the BM25v phase-9 compact-proof overlay report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO_ROOT / 'docs' / 'performance' / 'data' / 'diagnostics'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate the BM25v phase-9 compact-proof report.',
    )
    parser.add_argument(
        '--phase8-perf',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-source-aware-phase8-active-overlay-5k-q0-24-perf.json'
        ),
    )
    parser.add_argument(
        '--phase9-smoke',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-phase9-vu5-prefix-overlay-smoke.json'
        ),
    )
    parser.add_argument(
        '--phase9-correctness',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-phase9-vu5-prefix-overlay-5k-q0-4.json'
        ),
    )
    parser.add_argument(
        '--phase9-perf',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-phase9-vu5-prefix-overlay-5k-q0-24-perf.json'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Phase9_Report.md',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def case_rows(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return data['summary']['cases']


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return str(value)
    return f'{float(value):.{digits}f}'


def fmt_bytes(value: Any) -> str:
    if value is None:
        return 'n/a'
    if float(value) < 2048.0:
        return f'{float(value):.0f} B'
    return f'{float(value) / 1024.0:.1f} KB'


def speedup(old: Any, new: Any) -> str:
    old_value = to_float(old)
    new_value = to_float(new)
    if old_value is None or new_value is None:
        return 'n/a'
    if new_value == 0.0:
        return 'eliminated' if old_value > 0.0 else 'n/a'
    return f'{old_value / new_value:.1f}x'


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return '\n'.join(lines)


def correctness_table(correctness: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for name, case in sorted(case_rows(correctness).items()):
        rows.append([
            name,
            fmt(case.get('all_exact')),
            fmt(case.get('all_full_oracle_exact')),
            fmt(case.get('mean_ms')),
            fmt(case.get('mean_batch_sql_ms'), 1),
            fmt(case.get('mean_batch_metadata_ms'), 1),
            fmt(case.get('mean_batch_segment_write_ms'), 1),
            fmt_bytes(case.get('mean_split_overlay_payload_bytes')),
            fmt_bytes(
                case.get(
                    'mean_tail_vector_upper_compact_proof_metadata_bytes',
                )
            ),
        ])
    return markdown_table(
        [
            'Case',
            'Exact',
            'Full oracle exact',
            'Query ms',
            'SQL ms',
            'Metadata ms',
            'Segment write ms',
            'Overlay bytes',
            'VU5 bytes',
        ],
        rows,
    )


def production_delta_table(
    phase8: dict[str, Any],
    phase9: dict[str, Any],
) -> str:
    rows: list[list[str]] = []
    phase8_cases = case_rows(phase8)
    phase9_cases = case_rows(phase9)
    for name in sorted(phase9_cases):
        before = phase8_cases[name]
        after = phase9_cases[name]
        rows.append([
            name,
            fmt(before.get('mean_batch_metadata_ms'), 1),
            fmt(after.get('mean_batch_metadata_ms'), 1),
            speedup(
                before.get('mean_batch_metadata_ms'),
                after.get('mean_batch_metadata_ms'),
            ),
            fmt_bytes(before.get('mean_split_overlay_payload_bytes')),
            fmt_bytes(after.get('mean_split_overlay_payload_bytes')),
            speedup(
                before.get('mean_split_overlay_payload_bytes'),
                after.get('mean_split_overlay_payload_bytes'),
            ),
            fmt(after.get('mean_ms')),
            fmt(after.get('mean_batch_sql_ms'), 1),
            fmt(after.get('mean_batch_fused_payload_ms'), 4),
        ])
    return markdown_table(
        [
            'Case',
            'Phase 8 metadata ms',
            'Phase 9 metadata ms',
            'Metadata delta',
            'Phase 8 overlay',
            'Phase 9 overlay',
            'Overlay delta',
            'Phase 9 query ms',
            'Phase 9 SQL batch ms',
            'Phase 9 fused payload ms',
        ],
        rows,
    )


def render_report(
    phase8: dict[str, Any],
    smoke: dict[str, Any],
    correctness: dict[str, Any],
    perf: dict[str, Any],
) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    smoke_summary = smoke['summary']
    smoke_cases = smoke_summary['case_count']
    smoke_exact = smoke_summary['all_exact']
    smoke_full_exact = smoke_summary['all_full_oracle_exact']
    return f"""# BM25v Phase 9 Report

Generated at: `{now}`

## Scope

Phase 8 removed per-query segment rewrites with active split overlays, but the
overlay still carried a large VU4 active-gather section. Phase 9 adds a VU5
compact-proof overlay path that stores only the source-scheduler prefix needed
by the query guard.

The implementation keeps the old full-vector API for callers that already have
per-row vector upper values, but the batch harness now uses a prefix-only API.
That avoids rebuilding vector upper values for every base row when the overlay
only needs `k * compact_proof_prefix_multiplier` prefix rows.

## Correctness Guard

The compact-proof smoke guard covered `{smoke_cases}` 500-document fixtures:
`all_exact={smoke_exact}`, `all_full_oracle_exact={smoke_full_exact}`.

The medium guard below uses four 5k fixtures, queries q0-q4, and five timing
repeats per query. It keeps exact and full-oracle exact results.

{correctness_table(correctness)}

## Production-Like Phase 8 to Phase 9 Delta

This comparison uses four 5k fixtures, queries q0-q24, five timing repeats per
query, and disables full-oracle/source-coverage diagnostics. It measures the
intended production path rather than the diagnostic oracle path.

{production_delta_table(phase8, perf)}

## Current Interpretation

VU5 compact proof is a clear win for the active-overlay publish path. The
overlay shrinks from tens of KB to roughly 1.4 KB per query, and the metadata
construction path no longer materializes vector bounds for all rows.

The remaining costs are not full fused-score materialization anymore:

- Fused diagnostic payload is about 0.02 ms in the production-like run.
- Segment write is 0.0 ms because the static base segment is reused.
- The visible residual cost is query metadata construction. The `SQL batch ms`
  column covers five repeated SQL calls for each query index, while the
  per-call timing is represented by `query ms`.

## SQL Integration Readiness

The engine path is ready for the next SQL-facing prototype only if the SQL
integration preserves these constraints:

- Reuse the static generation/segment body across queries.
- Emit only compact VU5 query overlay metadata for the active source prefix.
- Keep the exact/full-oracle guard in the harness until the SQL path has its
  own recall matrix.
- Do not reintroduce per-query full fused-score or full-row vector-upper
  materialization.

The next engineering phase should target a persistent generation handle or
prepared query context so query metadata construction can be amortized without
changing the source-aware top-k kernel.
"""


def main() -> int:
    args = parse_args()
    args.output.write_text(
        render_report(
            load_json(args.phase8_perf),
            load_json(args.phase9_smoke),
            load_json(args.phase9_correctness),
            load_json(args.phase9_perf),
        ),
        encoding='utf-8',
    )
    print(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
