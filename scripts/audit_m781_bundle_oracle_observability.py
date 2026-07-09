#!/usr/bin/env python3
"""M781 bundle-oracle observability audit.

M779 proved a clean bundle oracle ceiling, while M780 showed that a deployable
selector only recovers diagnostic-scale gain.  This audit checks whether the
strict-positive bundle target is visible from the available qrels-free feature
space before any further training is attempted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m779_stable_bundle_oracle import (  # noqa: E402
    build_bundles,
    build_singles,
    load_surface,
    parse_surface,
)
from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


LABEL = 'query_strict_positive'
FEATURES = (
    'accepted_train_count',
    'best_train_count',
    'bundle_size',
    'cross_rate_at_100',
    'dim_0',
    'dim_1',
    'direction_0',
    'direction_1',
    'entropy_delta_at_100',
    'rr_min_delta_at_100',
    'scale_0',
    'scale_1',
    'tail_abs_share_at_100',
    'total_scale',
    'trace_mean_abs_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--surface',
        action='append',
        required=True,
        help='name,scale_rows,query_rows',
    )
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=7811)
    parser.add_argument('--top-singles', type=int, default=10)
    parser.add_argument('--max-bundles', type=int, default=32)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--title', default='M781 Bundle Oracle Observability')
    return parser.parse_args()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def row_features(row: dict[str, Any]) -> dict[str, float]:
    dims = [safe_float(value, -1.0) for value in row.get('dims', [])]
    directions = [safe_float(value) for value in row.get('directions', [])]
    scales = [safe_float(value) for value in row.get('scales', [])]
    features = {
        'accepted_train_count': safe_float(row.get('accepted_train_count')),
        'best_train_count': safe_float(row.get('best_train_count')),
        'bundle_size': safe_float(row.get('bundle_size', len(dims))),
        'dim_0': dims[0] if len(dims) > 0 else -1.0,
        'dim_1': dims[1] if len(dims) > 1 else -1.0,
        'direction_0': directions[0] if len(directions) > 0 else 0.0,
        'direction_1': directions[1] if len(directions) > 1 else 0.0,
        'scale_0': scales[0] if len(scales) > 0 else 0.0,
        'scale_1': scales[1] if len(scales) > 1 else 0.0,
        'total_scale': safe_float(row.get('total_scale')),
    }
    for name in FEATURES:
        features.setdefault(name, safe_float(row.get(name)))
    return features


def row_signature(row: dict[str, Any]) -> str:
    dims = ','.join(str(int(value)) for value in row.get('dims', []))
    directions = ','.join(f'{safe_float(value):+.0f}' for value in row.get('directions', []))
    scales = ','.join(f'{safe_float(value):.3g}' for value in row.get('scales', []))
    return f'dims={dims};dirs={directions};scales={scales}'


def flatten_rows(
    surfaces: list[dict[str, Any]],
    split: str,
) -> list[dict[str, Any]]:
    rows = []
    for surface in surfaces:
        for row in surface['rows'][split]:
            rows.append({
                'features': row_features(row),
                'label': bool(row.get(LABEL, False)),
                'query_id': str(row['query_id']),
                'row': row,
                'signature': row_signature(row),
                'split': split,
                'surface': surface['name'],
                'task': str(row['task']),
                'utility_delta': safe_float(row.get('utility_delta')),
            })
    return rows


def standardized_effect(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size == 0 or neg.size == 0:
        return 0.0
    denom = float(np.std(np.concatenate([pos, neg])))
    if denom <= 1.0e-12:
        return 0.0
    return float((np.mean(pos) - np.mean(neg)) / denom)


def feature_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    y = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    stats = []
    for name in FEATURES:
        x = np.asarray([row['features'].get(name, 0.0) for row in rows])
        pos = x[y == 1]
        neg = x[y == 0]
        auc = 0.5
        if len(set(y.tolist())) == 2 and len(set(x.tolist())) > 1:
            raw_auc = float(roc_auc_score(y, x))
            auc = max(raw_auc, 1.0 - raw_auc)
        stats.append({
            'auc_abs': auc,
            'effect': standardized_effect(pos, neg),
            'feature': name,
            'negative_mean': float(np.mean(neg)) if neg.size else 0.0,
            'positive_mean': float(np.mean(pos)) if pos.size else 0.0,
        })
    stats.sort(key=lambda row: row['auc_abs'], reverse=True)
    return stats


def split_feature_transfer(
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    dev_y = np.asarray([int(row['label']) for row in dev_rows], dtype=np.int64)
    test_y = np.asarray([int(row['label']) for row in test_rows], dtype=np.int64)
    transfer = []
    for name in FEATURES:
        dev_x = np.asarray([row['features'].get(name, 0.0) for row in dev_rows])
        test_x = np.asarray([row['features'].get(name, 0.0) for row in test_rows])
        if len(set(dev_y.tolist())) < 2 or len(set(dev_x.tolist())) <= 1:
            continue
        raw_dev_auc = float(roc_auc_score(dev_y, dev_x))
        sign = 1.0 if raw_dev_auc >= 0.5 else -1.0
        train_auc = max(raw_dev_auc, 1.0 - raw_dev_auc)
        eval_auc = 0.5
        if len(set(test_y.tolist())) == 2 and len(set(test_x.tolist())) > 1:
            signed_x = sign * test_x
            eval_auc = float(roc_auc_score(test_y, signed_x))
        transfer.append({
            'eval_auc': eval_auc,
            'feature': name,
            'sign': sign,
            'train_auc': train_auc,
        })
    transfer.sort(key=lambda row: row['eval_auc'], reverse=True)
    return transfer


def task_signature_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    task_counts: dict[str, Counter[str]] = defaultdict(Counter)
    signature_counts: dict[str, Counter[str]] = defaultdict(Counter)
    query_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        label = bool(row['label'])
        task = str(row['task'])
        signature = str(row['signature'])
        query_key = f"{task}:{row['query_id']}"
        task_counts[task]['rows'] += 1
        signature_counts[signature]['rows'] += 1
        query_counts[query_key]['rows'] += 1
        if label:
            task_counts[task]['positive'] += 1
            signature_counts[signature]['positive'] += 1
            query_counts[query_key]['positive'] += 1
    return {
        'query_top_positive': [
            {'query': key, **dict(value)}
            for key, value in sorted(
                query_counts.items(),
                key=lambda item: (-item[1]['positive'], item[0]),
            )[:20]
            if value['positive'] > 0
        ],
        'signature_counts': {
            key: dict(value)
            for key, value in sorted(
                signature_counts.items(),
                key=lambda item: (-item[1]['positive'], item[0]),
            )
        },
        'task_counts': {
            key: dict(value)
            for key, value in sorted(task_counts.items())
        },
    }


def overlap_report(
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    dev_positive_queries = {
        (row['task'], row['query_id'])
        for row in dev_rows
        if row['label']
    }
    test_positive_queries = {
        (row['task'], row['query_id'])
        for row in test_rows
        if row['label']
    }
    dev_positive_signatures = {
        row['signature']
        for row in dev_rows
        if row['label']
    }
    test_positive_signatures = {
        row['signature']
        for row in test_rows
        if row['label']
    }
    return {
        'dev_positive_queries': len(dev_positive_queries),
        'dev_positive_signatures': len(dev_positive_signatures),
        'query_intersection': len(
            dev_positive_queries.intersection(test_positive_queries)
        ),
        'signature_intersection': len(
            dev_positive_signatures.intersection(test_positive_signatures)
        ),
        'test_positive_queries': len(test_positive_queries),
        'test_positive_signatures': len(test_positive_signatures),
    }


def make_decision(payload: dict[str, Any]) -> str:
    transfer = payload['feature_transfer']
    best_eval_auc = max((row['eval_auc'] for row in transfer), default=0.5)
    overlap = payload['overlap']
    if best_eval_auc < 0.60:
        return (
            'M781 finds weak eval observability for strict-positive bundles. '
            'Do not continue selector tuning; add new interaction witnesses or '
            'change proposal generation.'
        )
    if overlap['signature_intersection'] <= 1:
        return (
            'M781 finds some feature signal but unstable positive signatures. '
            'Do not scale until proposal generation is made more stable.'
        )
    return (
        'M781 finds enough qrels-free observability to justify one bounded '
        'interaction-witness selector smoke.'
    )


def fmt(value: float) -> str:
    return f'{value:.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M781 audits whether the M779 strict-positive bundle oracle is visible',
        'from qrels-free native/bundle features before more selector training.',
        '',
        '## Counts',
        '',
        '| Split | Rows | Positives | Positive Queries | Positive Signatures |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for split in ('dev', 'test'):
        counts = payload['counts'][split]
        lines.append(
            '| {split} | {rows} | {pos} | {queries} | {sigs} |'.format(
                split=split,
                rows=counts['rows'],
                pos=counts['positives'],
                queries=counts['positive_queries'],
                sigs=counts['positive_signatures'],
            )
        )
    lines.extend([
        '',
        '## Feature Transfer',
        '',
        '| Feature | Train AUC | Eval AUC | Sign |',
        '| --- | ---: | ---: | ---: |',
    ])
    for row in payload['feature_transfer'][:12]:
        lines.append(
            '| {feature} | {train} | {eval} | {sign:+.0f} |'.format(
                feature=row['feature'],
                train=fmt(float(row['train_auc'])),
                eval=fmt(float(row['eval_auc'])),
                sign=float(row['sign']),
            )
        )
    lines.extend([
        '',
        '## Best Test Feature Separation',
        '',
        '| Feature | AUC(abs) | Effect | Positive Mean | Negative Mean |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['feature_stats']['test'][:12]:
        lines.append(
            '| {feature} | {auc} | {effect:+.3f} | {pos:.6g} | '
            '{neg:.6g} |'.format(
                feature=row['feature'],
                auc=fmt(float(row['auc_abs'])),
                effect=float(row['effect']),
                pos=float(row['positive_mean']),
                neg=float(row['negative_mean']),
            )
        )
    lines.extend([
        '',
        '## Positive Overlap',
        '',
        '- dev positive queries: {dev_positive_queries}'.format(
            **payload['overlap']
        ),
        '- test positive queries: {test_positive_queries}'.format(
            **payload['overlap']
        ),
        '- query intersection: {query_intersection}'.format(
            **payload['overlap']
        ),
        '- dev positive signatures: {dev_positive_signatures}'.format(
            **payload['overlap']
        ),
        '- test positive signatures: {test_positive_signatures}'.format(
            **payload['overlap']
        ),
        '- signature intersection: {signature_intersection}'.format(
            **payload['overlap']
        ),
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines))


def run(args: argparse.Namespace) -> dict[str, Any]:
    first_surface = parse_surface(args.surface[0])
    singles = build_singles(iter_jsonl(first_surface['scale_rows']), args.top_singles)
    bundles = build_bundles(
        singles,
        max_bundles=args.max_bundles,
        max_total_scale=args.max_total_scale,
    )
    surfaces = [
        load_surface(args=args, bundles=bundles, surface=parse_surface(raw))
        for raw in args.surface
    ]
    dev_rows = flatten_rows(surfaces, args.train_split)
    test_rows = flatten_rows(surfaces, args.eval_split)
    payload = {
        'bundles': bundles,
        'config': {
            'features': list(FEATURES),
            'label': LABEL,
            'surfaces': [
                {
                    'name': parse_surface(raw)['name'],
                    'raw': raw,
                }
                for raw in args.surface
            ],
        },
        'counts': {
            'dev': {
                'positive_queries': len({
                    (row['task'], row['query_id'])
                    for row in dev_rows
                    if row['label']
                }),
                'positive_signatures': len({
                    row['signature'] for row in dev_rows if row['label']
                }),
                'positives': sum(int(row['label']) for row in dev_rows),
                'rows': len(dev_rows),
            },
            'test': {
                'positive_queries': len({
                    (row['task'], row['query_id'])
                    for row in test_rows
                    if row['label']
                }),
                'positive_signatures': len({
                    row['signature'] for row in test_rows if row['label']
                }),
                'positives': sum(int(row['label']) for row in test_rows),
                'rows': len(test_rows),
            },
        },
        'feature_stats': {
            'dev': feature_stats(dev_rows),
            'test': feature_stats(test_rows),
        },
        'feature_transfer': split_feature_transfer(dev_rows, test_rows),
        'overlap': overlap_report(dev_rows, test_rows),
        'schema': 'm781_bundle_oracle_observability_v1',
        'top_counts': {
            'dev': task_signature_counts(dev_rows),
            'test': task_signature_counts(test_rows),
        },
    }
    payload['decision'] = make_decision(payload)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
