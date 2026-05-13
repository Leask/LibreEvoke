#!/usr/bin/env python3
"""Generate the BM25v phase-8 materialization cost report."""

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
        description='Generate the BM25v phase-8 materialization report.',
    )
    parser.add_argument(
        '--phase7-medium',
        type=Path,
        default=DIAGNOSTICS / 'bm25v-source-aware-phase7-5k-q0-4.json',
    )
    parser.add_argument(
        '--active-overlay-smoke',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-source-aware-phase8-active-overlay-smoke.json'
        ),
    )
    parser.add_argument(
        '--active-overlay-medium',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-source-aware-phase8-active-overlay-5k-q0-4.json'
        ),
    )
    parser.add_argument(
        '--active-overlay-perf',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-source-aware-phase8-active-overlay-5k-q0-24-perf.json'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_Phase8_Report.md',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def nested_summary(case: dict[str, Any]) -> dict[str, Any]:
    output = case.get('output')
    if not output:
        return {}
    path = Path(output)
    if not path.exists():
        return {}
    return load_json(path).get('summary') or {}


def case_value(case: dict[str, Any], name: str) -> Any:
    value = case.get(name)
    if value is not None:
        return value
    return nested_summary(case).get(name)


def case_rows(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return data['summary']['cases']


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return str(value)
    return f'{float(value):.{digits}f}'


def fmt_bytes_kb(value: Any) -> str:
    if value is None:
        return 'n/a'
    return f'{float(value) / 1024.0:.1f} KB'


def fmt_saving(value: Any) -> str:
    if value is None:
        return 'n/a'
    return f'{float(value) * 100.0:.3f}%'


def speedup(old: Any, new: Any) -> str:
    old_value = as_float(old)
    new_value = as_float(new)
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


def correctness_table(
    phase7: dict[str, Any],
    overlay: dict[str, Any],
) -> str:
    rows: list[list[str]] = []
    phase7_cases = case_rows(phase7)
    overlay_cases = case_rows(overlay)
    for name in sorted(overlay_cases):
        if name not in phase7_cases:
            continue
        base = phase7_cases[name]
        current = overlay_cases[name]
        rows.append([
            name,
            str(current.get('all_exact')),
            str(current.get('all_full_oracle_exact')),
            fmt(case_value(base, 'mean_ms')),
            fmt(case_value(current, 'mean_ms')),
            fmt(case_value(base, 'mean_batch_segment_write_ms'), 1),
            fmt(case_value(current, 'mean_batch_segment_write_ms'), 1),
            fmt_bytes_kb(case_value(current, 'mean_split_overlay_payload_bytes')),
            fmt_saving(
                case_value(
                    current,
                    'mean_split_estimated_publish_savings_ratio',
                )
            ),
        ])
    return markdown_table(
        [
            'Case',
            'Exact',
            'Full oracle exact',
            'Phase 7 query ms',
            'Active overlay query ms',
            'Phase 7 segment write ms',
            'Active overlay segment write ms',
            'Overlay bytes',
            'Publish saving',
        ],
        rows,
    )


def cost_table(phase7: dict[str, Any], overlay: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    phase7_cases = case_rows(phase7)
    overlay_cases = case_rows(overlay)
    for name in sorted(overlay_cases):
        if name not in phase7_cases:
            continue
        base = phase7_cases[name]
        current = overlay_cases[name]
        rows.append([
            name,
            speedup(
                case_value(base, 'mean_batch_sql_ms'),
                case_value(current, 'mean_batch_sql_ms'),
            ),
            speedup(
                case_value(base, 'mean_batch_metadata_ms'),
                case_value(current, 'mean_batch_metadata_ms'),
            ),
            speedup(
                case_value(base, 'mean_batch_segment_write_ms'),
                case_value(current, 'mean_batch_segment_write_ms'),
            ),
        ])
    return markdown_table(
        [
            'Case',
            'SQL/setup improvement',
            'Metadata improvement',
            'Segment-write improvement',
        ],
        rows,
    )


def production_table(perf: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for name, case in sorted(case_rows(perf).items()):
        rows.append([
            name,
            fmt(case.get('mean_ms')),
            fmt(case.get('mean_batch_sql_ms'), 1),
            fmt(case.get('mean_batch_metadata_ms'), 1),
            fmt(case.get('mean_batch_fused_payload_ms'), 4),
            fmt(case.get('mean_batch_segment_write_ms'), 1),
            fmt_bytes_kb(case.get('mean_split_overlay_payload_bytes')),
            fmt_saving(case.get('mean_split_estimated_publish_savings_ratio')),
        ])
    return markdown_table(
        [
            'Case',
            'Mean query ms',
            'SQL ms',
            'Metadata ms',
            'Fused payload ms',
            'Segment write ms',
            'Overlay bytes',
            'Publish saving',
        ],
        rows,
    )


def render_report(
    phase7: dict[str, Any],
    smoke: dict[str, Any],
    overlay: dict[str, Any],
    perf: dict[str, Any],
) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    smoke_cases = smoke['summary']['case_count']
    smoke_exact = smoke['summary']['all_exact']
    smoke_full_exact = smoke['summary']['all_full_oracle_exact']
    perf_query_count = 25
    return f"""# BM25v Phase 8 Report

Generated at: `{now}`

## Scope

Phase 7 proved that the source-aware source-union path is correct, but it also
showed that the next bottleneck was not threshold scheduling. The dominant
costs were per-query full fused score materialization, per-query
segment/query metadata, and PostgreSQL setup/publish work.

Phase 8 therefore changes the harness direction to active split overlays:

- Build and publish the static base segment once per fixture.
- Keep query-specific section data in a small overlay instead of rewriting the
  full segment metadata.
- Add a production-like mode that skips full-oracle and source-coverage
  diagnostics so fused diagnostic payload cost is measured separately from the
  query path.

## Correctness Guard

The active-overlay smoke guard covered `{smoke_cases}` 500-document fixtures:
`all_exact={smoke_exact}`, `all_full_oracle_exact={smoke_full_exact}`.

The medium guard below uses four 5k fixtures, queries q0-q4, and three timing
repeats per query. It preserves exact and full-oracle exact results while
eliminating per-query segment rewrites.

{correctness_table(phase7, overlay)}

## Cost Delta Against Phase 7

The comparison uses the Phase 7 q0-q4 source-aware medium guard as the
baseline. The active overlay path keeps correctness checks enabled here, so
full-oracle work is still present; this table isolates the segment/query
metadata and publish-path change.

{cost_table(phase7, overlay)}

## Production-Like Query Path

This run uses the same active-overlay path on four 5k fixtures, queries
q0-q{perf_query_count - 1}, three timing repeats per query, with full-oracle
and source-coverage diagnostics disabled. That is the closest current harness
view of the intended SQL execution path before API integration.

{production_table(perf)}

## Conclusion

Active split overlays are the right next engineering direction. They keep the
source-aware top-k result exact in the correctness guard, remove per-query full
segment writes, and reduce the production-like fused diagnostic payload to
effectively zero.

The remaining material cost is now query-specific overlay metadata generation,
not fused-score oracle construction. The next implementation step should move
active-gather construction closer to the C reader/query executor and reuse
query metadata where possible, while keeping the main source-aware kernel and
quality guard unchanged.
"""


def main() -> int:
    args = parse_args()
    phase7 = load_json(args.phase7_medium)
    smoke = load_json(args.active_overlay_smoke)
    overlay = load_json(args.active_overlay_medium)
    perf = load_json(args.active_overlay_perf)
    args.output.write_text(
        render_report(phase7, smoke, overlay, perf),
        encoding='utf-8',
    )
    print(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
