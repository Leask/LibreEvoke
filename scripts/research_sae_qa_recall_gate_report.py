#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SURFACES = ('qa_heldout', 'mix_dev_fullold')
METRICS = ('hit@100', 'hit@50', 'mrr@20')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare QA gate eval summaries against a recall anchor.',
    )
    parser.add_argument('--anchor-summary', type=Path, required=True)
    parser.add_argument('--anchor-label', required=True)
    parser.add_argument(
        '--eval-summary',
        action='append',
        default=[],
        metavar='NAME=PATH',
        help='Eval summary to include. Can be repeated.',
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def parse_named_path(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise ValueError(f'expected NAME=PATH: {value}')
    name, path = value.split('=', 1)
    return name, Path(path)


def pivot_rows(summary: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = {}
    for row in summary.get('rows') or []:
        label = str(row.get('checkpoint_label') or '')
        surface = str(row.get('surface') or '')
        if label and surface:
            output.setdefault(label, {})[surface] = row
    return output


def metric(row: dict[str, Any], name: str) -> float | None:
    value = row.get(f'sae_model.{name}')
    if value is None:
        return None
    return float(value)


def summarize_checkpoint(
    *,
    experiment: str,
    label: str,
    rows: dict[str, dict[str, Any]],
    anchor_rows: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    if any(surface not in rows for surface in SURFACES):
        return None
    result: dict[str, Any] = {
        'experiment': experiment,
        'checkpoint_label': label,
        'surfaces': {},
    }
    for surface in SURFACES:
        row = rows[surface]
        anchor = anchor_rows[surface]
        surface_payload: dict[str, Any] = {}
        for name in METRICS:
            value = metric(row, name)
            base = metric(anchor, name)
            surface_payload[name] = value
            surface_payload[f'delta_{name}_vs_anchor'] = (
                value - base
                if value is not None and base is not None
                else None
            )
        result['surfaces'][surface] = surface_payload
    for name in METRICS:
        values = [
            result['surfaces'][surface][name]
            for surface in SURFACES
            if result['surfaces'][surface][name] is not None
        ]
        deltas = [
            result['surfaces'][surface][f'delta_{name}_vs_anchor']
            for surface in SURFACES
            if result['surfaces'][surface][f'delta_{name}_vs_anchor'] is not None
        ]
        result[f'avg_{name}'] = sum(values) / len(values) if values else None
        result[f'min_delta_{name}_vs_anchor'] = min(deltas) if deltas else None
    result['recall_noharm_vs_anchor'] = all(
        (
            result['surfaces'][surface]['delta_hit@100_vs_anchor'] is not None
            and result['surfaces'][surface]['delta_hit@100_vs_anchor'] >= 0.0
            and result['surfaces'][surface]['delta_hit@50_vs_anchor'] is not None
            and result['surfaces'][surface]['delta_hit@50_vs_anchor'] >= 0.0
        )
        for surface in SURFACES
    )
    return result


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = payload['rows']
    lines = [
        '# QA Recall Gate Report',
        '',
        f"Anchor: `{payload['anchor_label']}`",
        '',
        '| rank | experiment | checkpoint | avg hit@100 | min d hit@100 | min d hit@50 | avg mrr@20 | noharm vs anchor |',
        '|---:|---|---|---:|---:|---:|---:|---|',
    ]
    for index, row in enumerate(rows[:20], start=1):
        lines.append(
            '| {rank} | {experiment} | {label} | {avg_hit100:.9f} | '
            '{min_d_hit100:+.9f} | {min_d_hit50:+.9f} | {avg_mrr:.9f} | {gate} |'.format(
                rank=index,
                experiment=row['experiment'],
                label=row['checkpoint_label'],
                avg_hit100=row['avg_hit@100'],
                min_d_hit100=row['min_delta_hit@100_vs_anchor'],
                min_d_hit50=row['min_delta_hit@50_vs_anchor'],
                avg_mrr=row['avg_mrr@20'],
                gate='yes' if row['recall_noharm_vs_anchor'] else 'no',
            ),
        )
    lines.extend(['', '## Surface Details', ''])
    for row in rows[:10]:
        lines.append(f"### {row['experiment']} / {row['checkpoint_label']}")
        for surface in SURFACES:
            surface_row = row['surfaces'][surface]
            lines.append(
                '- {surface}: hit@100 {h100:.9f} ({dh100:+.9f}), '
                'hit@50 {h50:.9f} ({dh50:+.9f}), '
                'mrr@20 {mrr:.9f} ({dmrr:+.9f})'.format(
                    surface=surface,
                    h100=surface_row['hit@100'],
                    dh100=surface_row['delta_hit@100_vs_anchor'],
                    h50=surface_row['hit@50'],
                    dh50=surface_row['delta_hit@50_vs_anchor'],
                    mrr=surface_row['mrr@20'],
                    dmrr=surface_row['delta_mrr@20_vs_anchor'],
                ),
            )
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    anchor_summary = read_json(args.anchor_summary)
    anchor_pivot = pivot_rows(anchor_summary)
    if args.anchor_label not in anchor_pivot:
        raise SystemExit(f'missing anchor label: {args.anchor_label}')
    anchor_rows = anchor_pivot[args.anchor_label]
    if any(surface not in anchor_rows for surface in SURFACES):
        raise SystemExit(f'anchor missing required surfaces: {args.anchor_label}')

    reports: list[dict[str, Any]] = []
    for item in args.eval_summary:
        experiment, path = parse_named_path(item)
        summary = read_json(path)
        for label, rows in pivot_rows(summary).items():
            if label.startswith('m1b_') or label.startswith('m3c_cont_'):
                continue
            report = summarize_checkpoint(
                experiment=experiment,
                label=label,
                rows=rows,
                anchor_rows=anchor_rows,
            )
            if report is not None:
                reports.append(report)
    reports.sort(
        key=lambda row: (
            bool(row['recall_noharm_vs_anchor']),
            float(
                row['avg_hit@100']
                if row['avg_hit@100'] is not None
                else -1.0
            ),
            float(
                row['min_delta_hit@100_vs_anchor']
                if row['min_delta_hit@100_vs_anchor'] is not None
                else -1.0
            ),
        ),
        reverse=True,
    )
    payload = {
        'anchor_label': args.anchor_label,
        'anchor_summary': str(args.anchor_summary),
        'surfaces': list(SURFACES),
        'rows': reports,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_md, payload)
    print(json.dumps({
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
        'rows': len(reports),
        'best': reports[0] if reports else None,
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
