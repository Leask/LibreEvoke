#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRICS = ('hit@100', 'hit@50', 'hit@20', 'hit@10', 'hit@1', 'mrr@20')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Aggregate QA broad validation eval JSON files.',
    )
    parser.add_argument('--eval-dir', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--baseline-label', default='m5b_step9000')
    parser.add_argument('--anchor-label', default='m6e_step4000')
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def metric(row: dict[str, Any], name: str) -> float | None:
    value = row.get(f'sae_model.{name}')
    return None if value is None else float(value)


def load_rows(eval_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(eval_dir.glob('*.json')):
        stem = path.stem
        if '__' not in stem:
            continue
        label, root_label = stem.split('__', 1)
        payload = read_json(path)
        all_group = payload.get('groups', {}).get('all') or {}
        row: dict[str, Any] = {
            'checkpoint_label': label,
            'candidate_root': payload.get('candidate_root'),
            'eval_json': str(path),
            'root_label': root_label,
            'rows': int(all_group.get('rows') or 0),
        }
        for scorer in ('sae_model', 'bm25_sae_model', 'bm25'):
            metrics = all_group.get(scorer) or {}
            for name in METRICS:
                row[f'{scorer}.{name}'] = metrics.get(name)
        rows.append(row)
    return rows


def summarize(
    rows: list[dict[str, Any]],
    *,
    baseline_label: str,
    anchor_label: str,
) -> dict[str, Any]:
    by_root: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_root.setdefault(str(row['root_label']), {})[
            str(row['checkpoint_label'])
        ] = row

    comparisons: list[dict[str, Any]] = []
    checkpoint_labels = sorted({str(row['checkpoint_label']) for row in rows})
    for label in checkpoint_labels:
        if label == baseline_label:
            continue
        root_rows: list[dict[str, Any]] = []
        for root_label, root_map in sorted(by_root.items()):
            row = root_map.get(label)
            baseline = root_map.get(baseline_label)
            anchor = root_map.get(anchor_label)
            if row is None:
                continue
            out: dict[str, Any] = {
                'candidate_root': row.get('candidate_root'),
                'checkpoint_label': label,
                'root_label': root_label,
                'rows': row.get('rows'),
            }
            for name in METRICS:
                value = metric(row, name)
                out[name] = value
                if baseline is not None:
                    base = metric(baseline, name)
                    out[f'delta_{name}_vs_{baseline_label}'] = (
                        value - base
                        if value is not None and base is not None
                        else None
                    )
                if anchor is not None:
                    anchor_value = metric(anchor, name)
                    out[f'delta_{name}_vs_{anchor_label}'] = (
                        value - anchor_value
                        if value is not None and anchor_value is not None
                        else None
                    )
            root_rows.append(out)
        if not root_rows:
            continue
        summary: dict[str, Any] = {
            'checkpoint_label': label,
            'roots_evaluated': len(root_rows),
            'roots': root_rows,
        }
        for compare_label in (baseline_label, anchor_label):
            for name in METRICS:
                delta_key = f'delta_{name}_vs_{compare_label}'
                deltas = [
                    float(row[delta_key])
                    for row in root_rows
                    if row.get(delta_key) is not None
                ]
                values = [
                    float(row[name])
                    for row in root_rows
                    if row.get(name) is not None
                ]
                summary[f'avg_{name}'] = (
                    sum(values) / len(values)
                    if values else None
                )
                summary[f'min_{delta_key}'] = min(deltas) if deltas else None
                summary[f'num_negative_{delta_key}'] = sum(
                    1 for delta in deltas if delta < 0.0
                )
        for compare_label in (baseline_label, anchor_label):
            summary[f'noharm_hit100_hit50_vs_{compare_label}'] = all(
                (
                    row.get(f'delta_hit@100_vs_{compare_label}') is not None
                    and row.get(f'delta_hit@100_vs_{compare_label}') >= 0.0
                    and row.get(f'delta_hit@50_vs_{compare_label}') is not None
                    and row.get(f'delta_hit@50_vs_{compare_label}') >= 0.0
                )
                for row in root_rows
            )
        comparisons.append(summary)

    comparisons.sort(
        key=lambda row: (
            bool(row.get(f'noharm_hit100_hit50_vs_{anchor_label}')),
            bool(row.get(f'noharm_hit100_hit50_vs_{baseline_label}')),
            float(row.get('avg_hit@100') or -1.0),
            float(row.get('avg_hit@50') or -1.0),
        ),
        reverse=True,
    )
    return {
        'anchor_label': anchor_label,
        'baseline_label': baseline_label,
        'checkpoints': checkpoint_labels,
        'comparisons': comparisons,
        'roots': sorted(by_root),
        'rows': rows,
    }


def fmt(value: Any, *, signed: bool = False) -> str:
    if value is None:
        return ''
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f'{number:+.9f}' if signed else f'{number:.9f}'


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline_label']
    anchor = payload['anchor_label']
    lines = [
        '# QA M7-0 Broad Validation Report',
        '',
        f'Baseline: `{baseline}`',
        f'Anchor: `{anchor}`',
        '',
        '## Aggregate',
        '',
        '| checkpoint | roots | avg hit@100 | avg hit@50 | min d hit@100 vs baseline | min d hit@50 vs baseline | min d hit@100 vs anchor | min d hit@50 vs anchor | noharm vs baseline | noharm vs anchor |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---|',
    ]
    for row in payload['comparisons']:
        lines.append(
            '| {label} | {roots} | {avg100} | {avg50} | {bd100} | {bd50} | '
            '{ad100} | {ad50} | {b_ok} | {a_ok} |'.format(
                label=row['checkpoint_label'],
                roots=row['roots_evaluated'],
                avg100=fmt(row.get('avg_hit@100')),
                avg50=fmt(row.get('avg_hit@50')),
                bd100=fmt(
                    row.get(f'min_delta_hit@100_vs_{baseline}'),
                    signed=True,
                ),
                bd50=fmt(
                    row.get(f'min_delta_hit@50_vs_{baseline}'),
                    signed=True,
                ),
                ad100=fmt(
                    row.get(f'min_delta_hit@100_vs_{anchor}'),
                    signed=True,
                ),
                ad50=fmt(
                    row.get(f'min_delta_hit@50_vs_{anchor}'),
                    signed=True,
                ),
                b_ok='yes' if row.get(f'noharm_hit100_hit50_vs_{baseline}') else 'no',
                a_ok='yes' if row.get(f'noharm_hit100_hit50_vs_{anchor}') else 'no',
            ),
        )
    lines.extend(['', '## Root Details', ''])
    for row in payload['comparisons']:
        lines.append(f"### {row['checkpoint_label']}")
        lines.append(
            '| root | rows | hit@100 | d100 vs baseline | d100 vs anchor | '
            'hit@50 | d50 vs baseline | d50 vs anchor | mrr@20 |',
        )
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for root in row['roots']:
            lines.append(
                '| {root} | {rows} | {h100} | {bd100} | {ad100} | '
                '{h50} | {bd50} | {ad50} | {mrr} |'.format(
                    root=root['root_label'],
                    rows=root['rows'],
                    h100=fmt(root.get('hit@100')),
                    bd100=fmt(root.get(f'delta_hit@100_vs_{baseline}'), signed=True),
                    ad100=fmt(root.get(f'delta_hit@100_vs_{anchor}'), signed=True),
                    h50=fmt(root.get('hit@50')),
                    bd50=fmt(root.get(f'delta_hit@50_vs_{baseline}'), signed=True),
                    ad50=fmt(root.get(f'delta_hit@50_vs_{anchor}'), signed=True),
                    mrr=fmt(root.get('mrr@20')),
                ),
            )
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    rows = load_rows(args.eval_dir)
    payload = summarize(
        rows,
        baseline_label=str(args.baseline_label),
        anchor_label=str(args.anchor_label),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_md, payload)
    print(json.dumps({
        'comparisons': len(payload['comparisons']),
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
        'roots': len(payload['roots']),
        'rows': len(rows),
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
