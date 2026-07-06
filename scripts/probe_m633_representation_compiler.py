#!/usr/bin/env python3
"""Probe M633 representation-side dense-tail compiler corrections.

M633 tests deterministic posting-representation support channels before any
learned correction.  It uses dense teacher only for audit and gate evaluation,
and does not use BM25, qrels, dataset ids, query ids, or doc ids as inference
features.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m628_top100_promotion_ranker import mean_metric
from train_m628_top100_promotion_ranker import numeric
from train_m632_support_aware_output_head import dense_kl
from train_m632_support_aware_output_head import load_rows
from train_m632_support_aware_output_head import metrics_for_query
from train_m632_support_aware_output_head import p1_rank
from train_m632_support_aware_output_head import row_key


DEFAULT_INPUT = Path(
    'runs/m630_p1p4_score_geometry_audit_smoke_v1/'
    'm630_p1p4_score_geometry_dataset.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m633_p1p7_representation_compiler_smoke_v1')

REPRESENTATION_FEATURES = (
    'atom_signed_dot',
    'atom_weighted_overlap',
    'atom_shared_count',
    'atom_shared_doc_frac',
    'atom_shared_query_frac',
    'atom_positive_mass',
    'atom_negative_mass',
    'atom_conflict_rate',
    'signed_margin',
    'support_energy',
    'mass_balance_ratio',
    'conflict_penalty',
    'atom_signed_dot_qz',
    'atom_signed_dot_minus_top100_mean',
    'signed_margin_qz',
    'signed_margin_minus_top100_mean',
    'support_energy_qz',
    'support_energy_minus_top100_mean',
    'atom_negative_mass_qz',
    'atom_conflict_rate_qz',
    'conflict_penalty_qz',
)

CHANNELS = (
    'signed_support',
    'conflict_suppressed_support',
    'overlap_support',
    'head_artifact_penalty',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Probe M633 representation compiler corrections.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--strength-grid', default='0.02,0.05,0.10,0.20,0.35')
    parser.add_argument('--preserve-top-k', type=int, default=20)
    parser.add_argument('--surface', default='m633_p1p7_smoke')
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    if args.preserve_top_k < 0 or args.preserve_top_k >= 100:
        raise ValueError('--preserve-top-k must be in [0, 99]')
    for value in parse_float_grid(args.strength_grid):
        if value == 0.0:
            raise ValueError('--strength-grid values must be non-zero')


def parse_float_grid(value: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in value.split(',') if item.strip())
    if not values:
        raise ValueError('expected comma-separated float grid')
    return values


def qz(values: list[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    if std <= 0.0:
        return [0.0 for _value in values]
    return [(value - mean) / std for value in values]


def contrast_label(row: dict[str, Any]) -> int | None:
    dense = row.get('dense_rank') is not None
    rank = p1_rank(row)
    if dense and 100 < rank <= 1000:
        return 1
    if not dense and rank <= 100:
        return 0
    return None


def contrast_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        label = contrast_label(row)
        if label is None:
            continue
        out = {
            'dataset': row['dataset'],
            'doc_id': row['doc_id'],
            'label': label,
            'p1_rank': row.get('p1_rank'),
            'query_id': row['query_id'],
            'split': row['split'],
        }
        for feature in REPRESENTATION_FEATURES:
            out[feature] = numeric(row, feature)
        result.append(out)
    return result


def cohen_d(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return 0.0
    mean_pos = sum(pos) / len(pos)
    mean_neg = sum(neg) / len(neg)
    var_pos = sum((value - mean_pos) ** 2 for value in pos) / len(pos)
    var_neg = sum((value - mean_neg) ** 2 for value in neg) / len(neg)
    pooled = math.sqrt((var_pos + var_neg) / 2.0)
    return 0.0 if pooled <= 0.0 else (mean_pos - mean_neg) / pooled


def auc(labels: list[int], values: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, values))


def channel_value(row: dict[str, Any], channel: str) -> float:
    signed_support = (
        numeric(row, 'signed_margin_qz')
        + 0.5 * numeric(row, 'support_energy_qz')
        + 0.25 * numeric(row, 'atom_signed_dot_qz')
        - 0.5 * numeric(row, 'conflict_penalty_qz')
    )
    if channel == 'signed_support':
        return signed_support
    if channel == 'conflict_suppressed_support':
        return (
            numeric(row, 'signed_margin_qz')
            - numeric(row, 'atom_negative_mass_qz')
            - numeric(row, 'atom_conflict_rate_qz')
        )
    if channel == 'overlap_support':
        return (
            0.5 * numeric(row, 'atom_weighted_overlap')
            + 0.25 * numeric(row, 'atom_shared_doc_frac')
            + 0.25 * numeric(row, 'atom_shared_query_frac')
            + 0.5 * numeric(row, 'signed_margin_qz')
        )
    if channel == 'head_artifact_penalty':
        return (
            signed_support
            - 0.25 * numeric(row, 'p1_score_qz')
            - 0.25 * numeric(row, 'atom_conflict_rate_qz')
        )
    raise ValueError(f'unknown channel: {channel}')


def summarize_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    contrast = contrast_rows(rows)
    labels = [int(row['label']) for row in contrast]
    feature_rows = []
    for feature in REPRESENTATION_FEATURES:
        positives = [numeric(row, feature) for row in contrast if row['label'] == 1]
        negatives = [numeric(row, feature) for row in contrast if row['label'] == 0]
        values = [numeric(row, feature) for row in contrast]
        feature_rows.append({
            'auc': auc(labels, values),
            'cohen_d': cohen_d(positives, negatives),
            'feature': feature,
            'negative_mean': sum(negatives) / len(negatives) if negatives else 0.0,
            'positive_mean': sum(positives) / len(positives) if positives else 0.0,
        })
    channel_rows = []
    for channel in CHANNELS:
        values = [channel_value(row, channel) for row in contrast]
        positives = [
            channel_value(row, channel)
            for row in contrast
            if row['label'] == 1
        ]
        negatives = [
            channel_value(row, channel)
            for row in contrast
            if row['label'] == 0
        ]
        channel_rows.append({
            'auc': auc(labels, values),
            'channel': channel,
            'cohen_d': cohen_d(positives, negatives),
            'negative_mean': sum(negatives) / len(negatives) if negatives else 0.0,
            'positive_mean': sum(positives) / len(positives) if positives else 0.0,
        })
    dataset_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {'dense_tail_positive': 0, 'false_head_negative': 0, 'rows': 0},
    )
    for row in contrast:
        item = dataset_counts[str(row['dataset'])]
        item['rows'] += 1
        if row['label'] == 1:
            item['dense_tail_positive'] += 1
        else:
            item['false_head_negative'] += 1
    return {
        'channel_summary': sorted(
            channel_rows,
            key=lambda row: abs(row['cohen_d']),
            reverse=True,
        ),
        'contrast_rows': len(contrast),
        'dataset_counts': dict(sorted(dataset_counts.items())),
        'feature_summary': sorted(
            feature_rows,
            key=lambda row: abs(row['cohen_d']),
            reverse=True,
        ),
        'positive_rows': sum(labels),
        'negative_rows': len(labels) - sum(labels),
    }


def augmented_scores(
    query_rows: list[dict[str, Any]],
    *,
    channel: str,
    preserve_top_k: int,
    strength: float,
) -> np.ndarray:
    raw_channel = [channel_value(row, channel) for row in query_rows]
    normalized = qz(raw_channel)
    scores = []
    for row, channel_score in zip(query_rows, normalized, strict=True):
        base = numeric(row, 'p1_zscore')
        if p1_rank(row) <= preserve_top_k:
            scores.append(base)
        else:
            scores.append(base + strength * channel_score)
    return np.asarray(scores, dtype=np.float64)


def ranked_rows(
    query_rows: list[dict[str, Any]],
    scores: np.ndarray,
    *,
    preserve_top_k: int,
) -> list[dict[str, Any]]:
    baseline = sorted(query_rows, key=lambda row: (p1_rank(row), str(row['doc_id'])))
    score_by_id = {
        str(row['doc_id']): float(score)
        for row, score in zip(query_rows, scores, strict=True)
    }
    top = baseline[:preserve_top_k]
    rest = baseline[preserve_top_k:]
    rest_sorted = sorted(
        rest,
        key=lambda row: (-score_by_id[str(row['doc_id'])], p1_rank(row)),
    )
    return top + rest_sorted


def evaluate_augmented(
    rows: list[dict[str, Any]],
    *,
    channel: str | None,
    preserve_top_k: int,
    split: str,
    strength: float,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split and row.get('candidate_present') is not False:
            grouped[row_key(row)].append(row)
    per_query = []
    dense_kls = []
    for key, query_rows in grouped.items():
        baseline = sorted(query_rows, key=lambda row: (p1_rank(row), str(row['doc_id'])))
        if channel is None:
            ranked = baseline
            scores = np.asarray(
                [numeric(row, 'p1_zscore') for row in query_rows],
                dtype=np.float64,
            )
        else:
            scores = augmented_scores(
                query_rows,
                channel=channel,
                preserve_top_k=preserve_top_k,
                strength=strength,
            )
            ranked = ranked_rows(
                query_rows,
                scores,
                preserve_top_k=preserve_top_k,
            )
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 1.0)
            for row in query_rows
            if int(row.get('label') or 0) > 0
        }
        qrel_count_total = int(
            max(
                [numeric(row, 'qrel_count_total') for row in query_rows]
                + [float(len(qrels))],
            ),
        )
        ideal_dcg_10 = max(
            [numeric(row, 'qrel_ideal_dcg_10') for row in query_rows]
            + [0.0],
        )
        dense_top100 = {
            str(row['doc_id'])
            for row in query_rows
            if row.get('dense_rank') is not None
        }
        kl = dense_kl(query_rows, scores)
        if kl is not None:
            dense_kls.append(kl)
        metrics = metrics_for_query(
            [str(row['doc_id']) for row in ranked],
            candidate_doc_ids={str(row['doc_id']) for row in query_rows},
            dense_top100=dense_top100,
            ideal_dcg_10=ideal_dcg_10,
            qrel_count_total=qrel_count_total,
            qrels=qrels,
        )
        dataset, query_id = key.split('\0', 1)
        per_query.append({
            'dataset': dataset,
            'metrics': metrics,
            'query_id': query_id,
        })
    metric_keys = (
        'candidate_upper_bound',
        'dense_overlap_at_100',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    )
    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in metric_keys
    }
    macro['dense_kl'] = sum(dense_kls) / len(dense_kls) if dense_kls else 0.0
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_query:
        by_dataset[row['dataset']].append(row['metrics'])
    return {
        'dataset_macro': {
            dataset: {
                key: mean_metric(metrics, key)
                for key in metric_keys
            }
            for dataset, metrics in sorted(by_dataset.items())
        },
        'macro': macro,
        'query_count': len(per_query),
    }


def metric_deltas(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    return {
        key: candidate['macro'].get(key, 0.0) - baseline['macro'].get(key, 0.0)
        for key in (
            'ndcg_at_10',
            'map_at_100',
            'recall_at_100',
            'mrr_at_20',
            'dense_overlap_at_100',
            'dense_kl',
        )
    }


def gate_status(deltas: dict[str, float], args: argparse.Namespace) -> str:
    if deltas['recall_at_100'] <= 0.0:
        return 'no_recall_signal'
    if deltas['ndcg_at_10'] < -args.ndcg_regression_tolerance:
        return 'ndcg_guard_failed'
    if deltas['mrr_at_20'] < -args.mrr_regression_tolerance:
        return 'mrr_guard_failed'
    if deltas['map_at_100'] < 0.0:
        return 'map_guard_failed'
    if deltas['dense_overlap_at_100'] < 0.0:
        return 'dense_overlap_guard_failed'
    return 'smoke_gate_passed'


def select_best(results: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        results,
        key=lambda row: (
            1 if row['gate_status'] == 'smoke_gate_passed' else 0,
            row['deltas']['recall_at_100'],
            row['deltas']['map_at_100'],
            row['deltas']['ndcg_at_10'],
        ),
    )


def write_eval_style(
    *,
    eval_root: Path,
    payload: dict[str, Any],
    source: str,
    source_key: str,
    surface: str,
) -> list[str]:
    written = []
    for dataset, summary in payload[source_key]['dataset_macro'].items():
        output = eval_root / surface / dataset / source / 'eval.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({
                'dataset': dataset,
                'schema': 'm633_eval_style_summary_v1',
                'source': source,
                'summary': summary,
                'surface': surface,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        written.append(str(output))
    return written


def render_audit_md(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M633-A / Representation Gap Audit',
        '',
        f"- Contrast rows: `{payload['contrast_rows']}`",
        f"- Dense-tail positives: `{payload['positive_rows']}`",
        f"- False-head negatives: `{payload['negative_rows']}`",
        '',
        '| Channel | AUC | Cohen d | Positive mean | Negative mean |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['channel_summary']:
        lines.append(
            f"| `{row['channel']}` | {(row['auc'] or 0.0):.6f} | "
            f"{row['cohen_d']:+.6f} | {row['positive_mean']:.6f} | "
            f"{row['negative_mean']:.6f} |"
        )
    lines.extend([
        '',
        '## Top Representation Feature Gaps',
        '',
        '| Feature | AUC | Cohen d | Positive mean | Negative mean |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['feature_summary'][:12]:
        lines.append(
            f"| `{row['feature']}` | {(row['auc'] or 0.0):.6f} | "
            f"{row['cohen_d']:+.6f} | {row['positive_mean']:.6f} | "
            f"{row['negative_mean']:.6f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def render_smoke_md(path: Path, payload: dict[str, Any]) -> None:
    best = payload['best_candidate']
    lines = [
        '# M633-B/C / Compiler Augmentation Smoke',
        '',
        f"- Status: `{payload['decision']['status']}`",
        f"- Reason: {payload['decision']['reason']}",
        f"- Best channel: `{best['channel']}`",
        f"- Best strength: `{best['strength']}`",
        '',
        '| Channel | Strength | Gate | dNDCG@10 | dMAP@100 | dRecall@100 | '
        'dMRR@20 | dDense overlap | dKL |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['grid_results']:
        delta = row['deltas']
        lines.append(
            f"| `{row['channel']}` | {row['strength']:.3f} | "
            f"`{row['gate_status']}` | {delta['ndcg_at_10']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | {delta['recall_at_100']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['dense_overlap_at_100']:+.6f} | "
            f"{delta['dense_kl']:+.6f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.input_jsonl)
    audit_payload = {
        'created_at_unix': time.time(),
        'input_jsonl': str(args.input_jsonl),
        'schema': 'm633_representation_gap_audit_v1',
        **summarize_audit(rows),
    }
    audit_json = output_root / 'm633_representation_gap_audit.json'
    audit_md = output_root / 'm633_representation_gap_audit.md'
    audit_json.write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_audit_md(audit_md, audit_payload)
    baseline = evaluate_augmented(
        rows,
        channel=None,
        preserve_top_k=args.preserve_top_k,
        split='eval',
        strength=0.0,
    )
    grid_results = []
    for channel in CHANNELS:
        for strength in parse_float_grid(args.strength_grid):
            candidate = evaluate_augmented(
                rows,
                channel=channel,
                preserve_top_k=args.preserve_top_k,
                split='eval',
                strength=strength,
            )
            deltas = metric_deltas(candidate, baseline)
            grid_results.append({
                'candidate': candidate,
                'channel': channel,
                'deltas': deltas,
                'gate_status': gate_status(deltas, args),
                'strength': strength,
            })
    best = select_best(grid_results)
    decision = {
        'reason': (
            'Deterministic representation correction passed the smoke gate.'
            if best['gate_status'] == 'smoke_gate_passed'
            else 'No deterministic representation correction passed the smoke '
            'gate.'
        ),
        'status': (
            'smoke_gate_passed'
            if best['gate_status'] == 'smoke_gate_passed'
            else 'stop_deterministic_augmentation_failed'
        ),
    }
    eval_root = output_root / 'eval_style'
    source = f"M633-{best['channel']}-{best['strength']:.3f}"
    eval_payload = {
        'baseline': baseline,
        'candidate': best['candidate'],
    }
    eval_outputs = []
    eval_outputs.extend(write_eval_style(
        eval_root=eval_root,
        payload=eval_payload,
        source='P1.3-a010',
        source_key='baseline',
        surface=args.surface,
    ))
    eval_outputs.extend(write_eval_style(
        eval_root=eval_root,
        payload=eval_payload,
        source=source,
        source_key='candidate',
        surface=args.surface,
    ))
    config_payload = {
        'best_channel': best['channel'],
        'best_gate_status': best['gate_status'],
        'best_strength': best['strength'],
        'channels': list(CHANNELS),
        'decision': decision,
        'preserve_top_k': args.preserve_top_k,
        'schema': 'm633_deterministic_correction_config_v1',
        'strength_grid': list(parse_float_grid(args.strength_grid)),
    }
    config_json = output_root / 'm633_deterministic_correction_config.json'
    config_json.write_text(
        json.dumps(config_payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    payload = {
        'audit': audit_payload,
        'baseline': baseline,
        'best_candidate': best,
        'config_json': str(config_json),
        'created_at_unix': time.time(),
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'eval_root': str(eval_root),
        'eval_style_outputs': eval_outputs,
        'grid_results': grid_results,
        'input_jsonl': str(args.input_jsonl),
        'schema': 'm633_representation_compiler_smoke_v1',
    }
    output_json = output_root / 'm633_compiler_augmentation_smoke.json'
    output_md = output_root / 'm633_compiler_augmentation_smoke.md'
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_smoke_md(output_md, payload)
    return {
        'audit_json': str(audit_json),
        'config_json': str(config_json),
        'decision': decision,
        'output_json': str(output_json),
    }


def main() -> int:
    payload = run(parse_args())
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
