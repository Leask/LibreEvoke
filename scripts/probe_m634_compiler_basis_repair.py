#!/usr/bin/env python3
"""Probe M634 dense-faithful compiler-basis repairs.

M634 keeps P1 and all recent scorer/output-head lines frozen.  It tests
deterministic representation-basis artifact suppression, not another learned
scorer over the same surface.  The correction uses only posting representation
families and preserves the head before evaluating dense-faithfulness gates.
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

from train_m628_top100_promotion_ranker import dcg
from train_m628_top100_promotion_ranker import mean_metric
from train_m628_top100_promotion_ranker import numeric
from train_m628_top100_promotion_ranker import rank_value
from train_m632_support_aware_output_head import dense_kl


DEFAULT_INPUT = Path(
    'runs/m630_p1p4_score_geometry_audit_smoke_v1/'
    'm630_p1p4_score_geometry_dataset.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m634_p1p8_compiler_basis_repair_smoke_v1')

ARTIFACT_FAMILIES = (
    'margin_artifact',
    'support_artifact',
    'negative_low_conflict_artifact',
    'overlap_artifact',
    'basis_artifact',
)

AUDIT_FEATURES = (
    'atom_signed_dot_qz',
    'signed_margin_qz',
    'support_energy_qz',
    'atom_negative_mass_qz',
    'atom_conflict_rate_qz',
    'conflict_penalty_qz',
    'atom_weighted_overlap',
    'atom_shared_doc_frac',
    'atom_shared_query_frac',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Probe M634 compiler-basis artifact repair.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--surface', default='m634_p1p8_smoke')
    parser.add_argument('--split', default='eval')
    parser.add_argument('--preserve-top-k', type=int, default=20)
    parser.add_argument('--strength-grid', default='0.02,0.05,0.10,0.20,0.35')
    parser.add_argument('--threshold-grid', default='0.00,0.50,1.00,1.50')
    parser.add_argument('--shift-cap-grid', default='0.05,0.10,0.20,0.35')
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--dense-overlap-tolerance', type=float, default=0.0)
    parser.add_argument('--dense-kl-regression-tolerance', type=float, default=0.02)
    parser.add_argument('--min-positive-datasets', type=int, default=2)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    if args.preserve_top_k < 0 or args.preserve_top_k >= 100:
        raise ValueError('--preserve-top-k must be in [0, 99]')
    for value in parse_float_grid(args.strength_grid):
        if value <= 0.0:
            raise ValueError('--strength-grid values must be positive')
    for value in parse_float_grid(args.shift_cap_grid):
        if value <= 0.0:
            raise ValueError('--shift-cap-grid values must be positive')
    if args.min_positive_datasets <= 0:
        raise ValueError('--min-positive-datasets must be positive')


def parse_float_grid(value: str) -> tuple[float, ...]:
    result = tuple(float(item.strip()) for item in value.split(',') if item.strip())
    if not result:
        raise ValueError('expected comma-separated float grid')
    return result


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def row_key(row: dict[str, Any]) -> str:
    return f"{row['dataset']}\0{row['query_id']}"


def p1_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'p1_rank') or 1_000_000_000


def zscores(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float64)
    std = float(np.std(values))
    if std <= 0.0:
        return np.zeros_like(values, dtype=np.float64)
    return (values.astype(np.float64) - float(np.mean(values))) / std


def add_base_features(row: dict[str, Any]) -> None:
    positive = numeric(row, 'atom_positive_mass')
    negative = numeric(row, 'atom_negative_mass')
    support = positive + negative
    margin = positive - negative
    conflict = numeric(row, 'atom_conflict_rate')
    row['signed_margin'] = margin
    row['support_energy'] = support
    row['conflict_penalty'] = conflict * support
    row['mass_balance_ratio'] = margin / support if support > 0.0 else 0.0


def load_rows_fast(path: Path) -> list[dict[str, Any]]:
    rows = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(path):
        if 'split' not in row:
            raise ValueError(f'{path}: missing split in row')
        item = dict(row)
        add_base_features(item)
        rows.append(item)
        grouped[row_key(item)].append(item)
    qlocal = (
        'atom_signed_dot',
        'signed_margin',
        'support_energy',
        'atom_negative_mass',
        'atom_conflict_rate',
        'conflict_penalty',
    )
    top_mean = ('atom_signed_dot', 'signed_margin', 'support_energy')
    for query_rows in grouped.values():
        for key in qlocal:
            values = np.asarray([numeric(row, key) for row in query_rows])
            normalized = zscores(values)
            for row, value in zip(query_rows, normalized, strict=True):
                row[f'{key}_qz'] = float(value)
        top100 = [row for row in query_rows if p1_rank(row) <= 100]
        for key in top_mean:
            mean = (
                sum(numeric(row, key) for row in top100) / len(top100)
                if top100 else 0.0
            )
            for row in query_rows:
                row[f'{key}_minus_top100_mean'] = numeric(row, key) - mean
    return rows


def artifact_value(row: dict[str, Any], family: str) -> float:
    margin = numeric(row, 'signed_margin_qz')
    signed_dot = numeric(row, 'atom_signed_dot_qz')
    support = numeric(row, 'support_energy_qz')
    negative = numeric(row, 'atom_negative_mass_qz')
    conflict = numeric(row, 'atom_conflict_rate_qz')
    penalty = numeric(row, 'conflict_penalty_qz')
    overlap = numeric(row, 'atom_weighted_overlap')
    doc_frac = numeric(row, 'atom_shared_doc_frac')
    query_frac = numeric(row, 'atom_shared_query_frac')
    if family == 'margin_artifact':
        return margin + signed_dot - conflict
    if family == 'support_artifact':
        return margin + 0.5 * support + 0.25 * signed_dot - 0.75 * conflict
    if family == 'negative_low_conflict_artifact':
        return negative + 0.25 * support - conflict
    if family == 'overlap_artifact':
        return 0.5 * overlap + 0.25 * doc_frac + 0.25 * query_frac + margin - conflict
    if family == 'basis_artifact':
        return (
            0.75 * margin
            + 0.75 * signed_dot
            + 0.25 * support
            - conflict
            - 0.25 * penalty
        )
    raise ValueError(f'unknown artifact family: {family}')


def contrast_label(row: dict[str, Any]) -> int | None:
    dense = row.get('dense_rank') is not None
    rank = p1_rank(row)
    if dense and 100 < rank <= 1000:
        return 1
    if not dense and rank <= 100:
        return 0
    return None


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


def summarize_artifacts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    contrast = []
    for row in rows:
        label = contrast_label(row)
        if label is not None:
            contrast.append((row, label))
    labels = [label for _row, label in contrast]
    family_rows = []
    for family in ARTIFACT_FAMILIES:
        values = [artifact_value(row, family) for row, _label in contrast]
        positives = [
            artifact_value(row, family)
            for row, label in contrast
            if label == 1
        ]
        negatives = [
            artifact_value(row, family)
            for row, label in contrast
            if label == 0
        ]
        family_rows.append({
            'auc': auc(labels, values),
            'cohen_d': cohen_d(positives, negatives),
            'family': family,
            'negative_mean': sum(negatives) / len(negatives) if negatives else 0.0,
            'positive_mean': sum(positives) / len(positives) if positives else 0.0,
        })
    feature_rows = []
    for feature in AUDIT_FEATURES:
        values = [numeric(row, feature) for row, _label in contrast]
        positives = [
            numeric(row, feature)
            for row, label in contrast
            if label == 1
        ]
        negatives = [
            numeric(row, feature)
            for row, label in contrast
            if label == 0
        ]
        feature_rows.append({
            'auc': auc(labels, values),
            'cohen_d': cohen_d(positives, negatives),
            'feature': feature,
            'negative_mean': sum(negatives) / len(negatives) if negatives else 0.0,
            'positive_mean': sum(positives) / len(positives) if positives else 0.0,
        })
    dataset_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {'dense_tail_positive': 0, 'false_head_negative': 0, 'rows': 0},
    )
    for row, label in contrast:
        item = dataset_counts[str(row['dataset'])]
        item['rows'] += 1
        if label == 1:
            item['dense_tail_positive'] += 1
        else:
            item['false_head_negative'] += 1
    return {
        'contrast_rows': len(contrast),
        'dataset_counts': dict(sorted(dataset_counts.items())),
        'family_summary': sorted(
            family_rows,
            key=lambda row: abs(row['cohen_d']),
            reverse=True,
        ),
        'feature_summary': sorted(
            feature_rows,
            key=lambda row: abs(row['cohen_d']),
            reverse=True,
        ),
        'negative_rows': len(labels) - sum(labels),
        'positive_rows': sum(labels),
    }


def repaired_scores(
    query_rows: list[dict[str, Any]],
    *,
    family: str,
    preserve_top_k: int,
    shift_cap: float,
    strength: float,
    threshold: float,
) -> np.ndarray:
    artifact = np.asarray([artifact_value(row, family) for row in query_rows])
    artifact_z = zscores(artifact)
    scores = []
    for row, value in zip(query_rows, artifact_z, strict=True):
        base = numeric(row, 'p1_zscore')
        if p1_rank(row) <= preserve_top_k:
            scores.append(base)
            continue
        excess = max(0.0, float(value) - threshold)
        shift = -min(shift_cap, strength * excess)
        scores.append(base + shift)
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


def metrics_for_query(
    ranked_doc_ids: list[str],
    *,
    candidate_doc_ids: set[str],
    dense_top20: set[str],
    dense_top50: set[str],
    dense_top100: set[str],
    ideal_dcg_10: float,
    qrel_count_total: int,
    qrels: dict[str, float],
) -> dict[str, float]:
    if qrel_count_total <= 0:
        return {
            'candidate_upper_bound': 0.0,
            'dense_overlap_at_20': 0.0,
            'dense_overlap_at_50': 0.0,
            'dense_overlap_at_100': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.0,
        }
    top10_rels = [qrels.get(doc_id, 0.0) for doc_id in ranked_doc_ids[:10]]
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:100], start=1):
        if doc_id in qrels:
            hits += 1
            precision_sum += hits / rank
    reciprocal = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:20], start=1):
        if doc_id in qrels:
            reciprocal = 1.0 / rank
            break
    candidate_hits = sum(1 for doc_id in candidate_doc_ids if doc_id in qrels)
    top20 = set(ranked_doc_ids[:20])
    top50 = set(ranked_doc_ids[:50])
    top100 = set(ranked_doc_ids[:100])
    return {
        'candidate_upper_bound': candidate_hits / qrel_count_total,
        'dense_overlap_at_20': len(top20 & dense_top20) / 20.0,
        'dense_overlap_at_50': len(top50 & dense_top50) / 50.0,
        'dense_overlap_at_100': len(top100 & dense_top100) / 100.0,
        'map_at_100': precision_sum / qrel_count_total,
        'mrr_at_20': reciprocal,
        'ndcg_at_10': (
            dcg(top10_rels) / ideal_dcg_10 if ideal_dcg_10 > 0.0 else 0.0
        ),
        'recall_at_100': hits / qrel_count_total,
    }


def evaluate(
    rows: list[dict[str, Any]],
    *,
    family: str | None,
    preserve_top_k: int,
    shift_cap: float,
    split: str,
    strength: float,
    threshold: float,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == split and row.get('candidate_present') is not False:
            grouped[row_key(row)].append(row)
    per_query = []
    dense_kls = []
    for key, query_rows in grouped.items():
        baseline = sorted(query_rows, key=lambda row: (p1_rank(row), str(row['doc_id'])))
        if family is None:
            scores = np.asarray([numeric(row, 'p1_zscore') for row in query_rows])
            ranked = baseline
        else:
            scores = repaired_scores(
                query_rows,
                family=family,
                preserve_top_k=preserve_top_k,
                shift_cap=shift_cap,
                strength=strength,
                threshold=threshold,
            )
            ranked = ranked_rows(query_rows, scores, preserve_top_k=preserve_top_k)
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
        dense_top20 = {
            str(row['doc_id'])
            for row in query_rows
            if rank_value(row, 'dense_rank') is not None
            and (rank_value(row, 'dense_rank') or 10**9) <= 20
        }
        dense_top50 = {
            str(row['doc_id'])
            for row in query_rows
            if rank_value(row, 'dense_rank') is not None
            and (rank_value(row, 'dense_rank') or 10**9) <= 50
        }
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
            dense_top20=dense_top20,
            dense_top50=dense_top50,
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
        'dense_overlap_at_20',
        'dense_overlap_at_50',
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
    keys = (
        'ndcg_at_10',
        'map_at_100',
        'recall_at_100',
        'mrr_at_20',
        'dense_overlap_at_20',
        'dense_overlap_at_50',
        'dense_overlap_at_100',
        'dense_kl',
    )
    return {
        key: candidate['macro'].get(key, 0.0) - baseline['macro'].get(key, 0.0)
        for key in keys
    }


def dataset_deltas(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, dict[str, float]]:
    result = {}
    for dataset, row in candidate['dataset_macro'].items():
        base = baseline['dataset_macro'].get(dataset, {})
        result[dataset] = {
            key: row.get(key, 0.0) - base.get(key, 0.0)
            for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20')
        }
    return result


def positive_recall_dataset_count(deltas: dict[str, dict[str, float]]) -> int:
    return sum(
        1 for row in deltas.values()
        if row.get('recall_at_100', 0.0) > 0.0
    )


def gate_status(
    deltas: dict[str, float],
    per_dataset_delta: dict[str, dict[str, float]],
    args: argparse.Namespace,
) -> str:
    if deltas['recall_at_100'] <= 0.0:
        return 'no_recall_signal'
    if deltas['ndcg_at_10'] < -args.ndcg_regression_tolerance:
        return 'ndcg_guard_failed'
    if deltas['mrr_at_20'] < -args.mrr_regression_tolerance:
        return 'mrr_guard_failed'
    if deltas['map_at_100'] < 0.0:
        return 'map_guard_failed'
    overlap_tolerance = args.dense_overlap_tolerance
    if deltas['dense_overlap_at_20'] < -overlap_tolerance:
        return 'dense_overlap20_guard_failed'
    if deltas['dense_overlap_at_50'] < -overlap_tolerance:
        return 'dense_overlap50_guard_failed'
    if deltas['dense_overlap_at_100'] < -overlap_tolerance:
        return 'dense_overlap100_guard_failed'
    if deltas['dense_kl'] > args.dense_kl_regression_tolerance:
        return 'dense_kl_guard_failed'
    if positive_recall_dataset_count(per_dataset_delta) < args.min_positive_datasets:
        return 'dataset_support_guard_failed'
    return 'smoke_gate_passed'


def select_best(results: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        results,
        key=lambda row: (
            1 if row['gate_status'] == 'smoke_gate_passed' else 0,
            row['deltas']['recall_at_100'],
            row['deltas']['dense_overlap_at_100'],
            row['deltas']['map_at_100'],
            -row['deltas']['dense_kl'],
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
                'schema': 'm634_eval_style_summary_v1',
                'source': source,
                'summary': summary,
                'surface': surface,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        written.append(str(output))
    return written


def render_artifact_audit_md(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M634-A / Artifact Family Audit',
        '',
        f"- Contrast rows: `{payload['contrast_rows']}`",
        f"- Dense-tail positives: `{payload['positive_rows']}`",
        f"- False-head negatives: `{payload['negative_rows']}`",
        '',
        '| Family | AUC | Cohen d | Positive mean | Negative mean |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['family_summary']:
        lines.append(
            f"| `{row['family']}` | {(row['auc'] or 0.0):.6f} | "
            f"{row['cohen_d']:+.6f} | {row['positive_mean']:.6f} | "
            f"{row['negative_mean']:.6f} |"
        )
    lines.extend([
        '',
        '## Top Feature Families',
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
    delta = best['deltas']
    lines = [
        '# M634-B/C / Compiler-Basis Repair Smoke',
        '',
        f"- Status: `{payload['decision']['status']}`",
        f"- Reason: {payload['decision']['reason']}",
        f"- Best family: `{best['family']}`",
        f"- Best strength: `{best['strength']}`",
        f"- Best threshold: `{best['threshold']}`",
        f"- Best shift cap: `{best['shift_cap']}`",
        f"- Best gate: `{best['gate_status']}`",
        '',
        '## Best Delta',
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
        f"| NDCG@10 | {delta['ndcg_at_10']:+.6f} |",
        f"| MAP@100 | {delta['map_at_100']:+.6f} |",
        f"| Recall@100 | {delta['recall_at_100']:+.6f} |",
        f"| MRR@20 | {delta['mrr_at_20']:+.6f} |",
        f"| dense overlap@20 | {delta['dense_overlap_at_20']:+.6f} |",
        f"| dense overlap@50 | {delta['dense_overlap_at_50']:+.6f} |",
        f"| dense overlap@100 | {delta['dense_overlap_at_100']:+.6f} |",
        f"| dense KL | {delta['dense_kl']:+.6f} |",
        '',
        '## Top Trials',
        '',
        '| Family | Strength | Threshold | Cap | Gate | dRecall | dMAP | '
        'dNDCG | dMRR | dOverlap100 | dKL |',
        '| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    top = sorted(
        payload['grid_results'],
        key=lambda row: (
            1 if row['gate_status'] == 'smoke_gate_passed' else 0,
            row['deltas']['recall_at_100'],
            row['deltas']['dense_overlap_at_100'],
        ),
        reverse=True,
    )[:20]
    for row in top:
        item = row['deltas']
        lines.append(
            f"| `{row['family']}` | {row['strength']:.3f} | "
            f"{row['threshold']:.3f} | {row['shift_cap']:.3f} | "
            f"`{row['gate_status']}` | {item['recall_at_100']:+.6f} | "
            f"{item['map_at_100']:+.6f} | {item['ndcg_at_10']:+.6f} | "
            f"{item['mrr_at_20']:+.6f} | "
            f"{item['dense_overlap_at_100']:+.6f} | "
            f"{item['dense_kl']:+.6f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def render_gap_delta_md(path: Path, payload: dict[str, Any]) -> None:
    best = payload['best']
    delta = best['delta']
    lines = [
        '# M634 / P1.8 Gap Delta Smoke',
        '',
        f"- Status: `{payload['status']}`",
        f"- Reason: {payload['reason']}",
        '',
        '| Field | Value |',
        '| --- | ---: |',
        f"| Family | {best['family']} |",
        f"| Strength | {best['strength']} |",
        f"| Threshold | {best['threshold']} |",
        f"| Shift cap | {best['shift_cap']} |",
        f"| Gate | {best['gate_status']} |",
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
        f"| NDCG@10 | {delta['ndcg_at_10']:+.6f} |",
        f"| MAP@100 | {delta['map_at_100']:+.6f} |",
        f"| Recall@100 | {delta['recall_at_100']:+.6f} |",
        f"| MRR@20 | {delta['mrr_at_20']:+.6f} |",
        f"| dense overlap@20 | {delta['dense_overlap_at_20']:+.6f} |",
        f"| dense overlap@50 | {delta['dense_overlap_at_50']:+.6f} |",
        f"| dense overlap@100 | {delta['dense_overlap_at_100']:+.6f} |",
        f"| dense KL | {delta['dense_kl']:+.6f} |",
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = load_rows_fast(args.input_jsonl)
    audit_payload = {
        'created_at_unix': time.time(),
        'input_jsonl': str(args.input_jsonl),
        'schema': 'm634_artifact_family_audit_v1',
        **summarize_artifacts(rows),
    }
    audit_json = args.output_root / 'm634_artifact_audit.json'
    audit_md = args.output_root / 'm634_artifact_audit.md'
    audit_json.write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_artifact_audit_md(audit_md, audit_payload)
    baseline = evaluate(
        rows,
        family=None,
        preserve_top_k=args.preserve_top_k,
        shift_cap=0.0,
        split=args.split,
        strength=0.0,
        threshold=0.0,
    )
    grid_results = []
    for family in ARTIFACT_FAMILIES:
        for strength in parse_float_grid(args.strength_grid):
            for threshold in parse_float_grid(args.threshold_grid):
                for shift_cap in parse_float_grid(args.shift_cap_grid):
                    candidate = evaluate(
                        rows,
                        family=family,
                        preserve_top_k=args.preserve_top_k,
                        shift_cap=shift_cap,
                        split=args.split,
                        strength=strength,
                        threshold=threshold,
                    )
                    deltas = metric_deltas(candidate, baseline)
                    per_dataset = dataset_deltas(candidate, baseline)
                    grid_results.append({
                        'candidate': candidate,
                        'dataset_deltas': per_dataset,
                        'deltas': deltas,
                        'family': family,
                        'gate_status': gate_status(deltas, per_dataset, args),
                        'shift_cap': shift_cap,
                        'strength': strength,
                        'threshold': threshold,
                    })
    best = select_best(grid_results)
    passed = best['gate_status'] == 'smoke_gate_passed'
    decision = {
        'reason': (
            'Compiler-basis artifact suppression passed the smoke gate.'
            if passed else
            'No compiler-basis artifact suppression passed the smoke gate.'
        ),
        'status': (
            'smoke_gate_passed'
            if passed else 'stop_compiler_basis_repair_failed'
        ),
    }
    eval_root = args.output_root / 'eval_style'
    source = (
        f"M634-{best['family']}-s{best['strength']:.3f}"
        f"-t{best['threshold']:.3f}-c{best['shift_cap']:.3f}"
    )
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
        'artifact_families': list(ARTIFACT_FAMILIES),
        'best_family': best['family'],
        'best_gate_status': best['gate_status'],
        'best_shift_cap': best['shift_cap'],
        'best_strength': best['strength'],
        'best_threshold': best['threshold'],
        'decision': decision,
        'dense_kl_regression_tolerance': args.dense_kl_regression_tolerance,
        'dense_overlap_tolerance': args.dense_overlap_tolerance,
        'preserve_top_k': args.preserve_top_k,
        'schema': 'm634_compiler_basis_repair_config_v1',
        'shift_cap_grid': list(parse_float_grid(args.shift_cap_grid)),
        'strength_grid': list(parse_float_grid(args.strength_grid)),
        'threshold_grid': list(parse_float_grid(args.threshold_grid)),
    }
    config_json = args.output_root / 'm634_compiler_basis_repair_config.json'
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
        'schema': 'm634_compiler_basis_repair_smoke_v1',
    }
    smoke_json = args.output_root / 'm634_compiler_basis_repair_smoke.json'
    smoke_md = args.output_root / 'm634_compiler_basis_repair_smoke.md'
    smoke_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_smoke_md(smoke_md, payload)
    gap_payload = {
        'best': {
            'delta': best['deltas'],
            'family': best['family'],
            'gate_status': best['gate_status'],
            'shift_cap': best['shift_cap'],
            'strength': best['strength'],
            'threshold': best['threshold'],
        },
        'reason': decision['reason'],
        'schema': 'm634_gap_delta_smoke_v1',
        'status': decision['status'],
    }
    gap_json = args.output_root / 'm634_gap_delta_smoke.json'
    gap_md = args.output_root / 'm634_gap_delta_smoke.md'
    gap_json.write_text(
        json.dumps(gap_payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_gap_delta_md(gap_md, gap_payload)
    root_audit = args.report_root / (
        'docs/research-reports/m0600-m0699/'
        'ii42-m634-p1p8-artifact-audit-report.md'
    )
    root_smoke = (
        args.report_root
        / 'docs/research-reports/m0600-m0699/'
        'ii42-m634-p1p8-compiler-basis-repair-smoke-report.md'
    )
    root_audit.parent.mkdir(parents=True, exist_ok=True)
    render_artifact_audit_md(root_audit, audit_payload)
    render_smoke_md(root_smoke, payload)
    return {
        'audit_json': str(audit_json),
        'config_json': str(config_json),
        'decision': decision,
        'gap_json': str(gap_json),
        'smoke_json': str(smoke_json),
    }


def main() -> int:
    payload = run(parse_args())
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
