#!/usr/bin/env python3
"""M1272 action-label transfer audit.

M1271 showed that movement action-value regressors do not transfer on hard-row
LODO.  M1272 audits whether safe-vs-unsafe action labels are stable across
datasets and mix actions before trying another model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1265_uniform_blend_observability import auc_score
from audit_m1269_doc_movement_observability import build_records
from replay_m1266_raw_uniform_interpolation import parse_mixes
from replay_m1266_raw_uniform_interpolation import variant_name
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1270_movement_action_detector_smoke import action_rows
from train_m1270_movement_action_detector_smoke import ensure_selected_counts


DEFAULT_OUTPUT_ROOT = Path('runs/m1272_action_label_transfer_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit action-label transfer across hard rows.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--mixes', default='0,0.25,0.5,0.75,1.0')
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'count': len(rows),
        'mean_score_delta': mean([float(row['score_delta']) for row in rows]),
        'safe_count': sum(int(row['label']) for row in rows),
        'safe_rate': mean([float(row['label']) for row in rows]),
    }


def group_table(
    rows: list[dict[str, Any]],
    *,
    keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row[key]) for key in keys)].append(row)
    output = []
    for group_key, group_rows in sorted(grouped.items()):
        summary = summarize_group(group_rows)
        for key, value in zip(keys, group_key, strict=True):
            summary[key] = value
        output.append(summary)
    return output


def feature_separability(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    feature_names = sorted({
        feature
        for row in rows
        for feature in row['features']
    })
    output = []
    for feature in feature_names:
        values = []
        safe_values = []
        unsafe_values = []
        for row in rows:
            value = float(row['features'].get(feature, 0.0))
            label = int(row['label'])
            values.append((value, label))
            if label:
                safe_values.append(value)
            else:
                unsafe_values.append(value)
        auc = auc_score(values)
        output.append({
            'auc': auc,
            'feature': feature,
            'oriented_auc': max(auc, 1.0 - auc),
            'safe_mean': mean(safe_values),
            'unsafe_mean': mean(unsafe_values),
        })
    return sorted(output, key=lambda row: row['oriented_auc'], reverse=True)


def dataset_leaveout_shift(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    datasets = sorted({str(row['dataset']) for row in rows})
    output = []
    for dataset in datasets:
        train = [row for row in rows if row['dataset'] != dataset]
        heldout = [row for row in rows if row['dataset'] == dataset]
        output.append({
            'heldout_dataset': dataset,
            'heldout': summarize_group(heldout),
            'train': summarize_group(train),
        })
    return output


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1272 Action Label Transfer Audit',
        '',
        'M1272 audits whether safe-vs-unsafe movement-action labels are stable',
        'across hard-row datasets and mix actions.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Action count: `{payload["action_count"]}`',
        '',
        '## By Dataset',
        '',
        '| Dataset | Count | SafeRate | MeanScoreDelta |',
        '| --- | ---: | ---: | ---: |',
    ]
    for row in payload['by_dataset']:
        lines.append(
            f'| `{row["dataset"]}` | {row["count"]} | '
            f'{row["safe_rate"]:.4f} | {row["mean_score_delta"]:.6f} |'
        )
    lines.extend([
        '',
        '## By Mix',
        '',
        '| Mix | Count | SafeRate | MeanScoreDelta |',
        '| --- | ---: | ---: | ---: |',
    ])
    for row in payload['by_variant']:
        lines.append(
            f'| `{row["variant"]}` | {row["count"]} | '
            f'{row["safe_rate"]:.4f} | {row["mean_score_delta"]:.6f} |'
        )
    lines.extend([
        '',
        '## Top Feature Separability',
        '',
        '| Feature | OrientedAUC | AUC | SafeMean | UnsafeMean |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['feature_separability'][:12]:
        lines.append(
            f'| `{row["feature"]}` | {row["oriented_auc"]:.4f} | '
            f'{row["auc"]:.4f} | {row["safe_mean"]:.6f} | '
            f'{row["unsafe_mean"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    rates = [row['safe_rate'] for row in payload['by_dataset']]
    best_auc = payload['feature_separability'][0]['oriented_auc']
    if max(rates) - min(rates) > 0.15:
        return (
            'Safe-action label rate shifts strongly across datasets.  The next '
            'step should address dataset/row transfer before another ranker.'
        )
    if best_auc < 0.70:
        return (
            'Action labels are not cleanly separable from current movement '
            'features.  Change action source or supervision.'
        )
    return (
        'Action labels are separable enough, but previous models failed; the '
        'next step should use a row-balanced/listwise objective rather than '
        'pointwise classification or regression.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    mixes = parse_mixes(args.mixes)
    raw_variant = variant_name(0.0)
    _dataset_rows, records = build_records(args, mixes)
    ensure_selected_counts(records, raw_variant=raw_variant)
    rows = action_rows(records, raw_variant=raw_variant)
    output_json = args.output_json or (
        args.output_root / 'm1272_action_label_transfer.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1272_action_label_transfer.md'
    )
    payload = {
        'action_count': len(rows),
        'by_dataset': group_table(rows, keys=('dataset',)),
        'by_dataset_variant': group_table(rows, keys=('dataset', 'variant')),
        'by_variant': group_table(rows, keys=('variant',)),
        'created_at_unix': time.time(),
        'datasets': parse_csv(args.datasets),
        'elapsed_seconds': time.monotonic() - started,
        'feature_separability': feature_separability(rows),
        'lodo_shift': dataset_leaveout_shift(rows),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1272_action_label_transfer_v1',
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'action_count': payload['action_count'],
        'by_dataset': payload['by_dataset'],
        'by_variant': payload['by_variant'],
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'top_features': payload['feature_separability'][:8],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
