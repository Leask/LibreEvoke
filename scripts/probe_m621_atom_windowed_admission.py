#!/usr/bin/env python3
"""Probe M621 atom-interaction bottom-slot admission.

M621 is a diagnostic scorer probe.  It does not train a model and does not
change the P1 encoder/posting generator.  It uses native P1 atom interactions
identified by M620 to decide whether a lower-ranked candidate should be
admitted into the bottom of top100.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m620_atom_interaction_separability import FEATURES as ATOM_FEATURES
from audit_m620_atom_interaction_separability import dataset_from_gap_path
from audit_m620_atom_interaction_separability import example_features
from audit_m620_atom_interaction_separability import gap_paths
from audit_m620_atom_interaction_separability import iter_jsonl
from audit_m620_atom_interaction_separability import load_atom_maps
from audit_m620_atom_interaction_separability import rank_value
from train_m617_recovery_ranker import metrics_for_query
from train_m617_recovery_ranker import zscores


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m621_p1p3_atom_windowed_admission_v1')

METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


@dataclass(frozen=True)
class AtomAdmissionConfig:
    feature: str
    feature_blend_alpha: float
    max_rank: int
    preserve_top_k: int

    @property
    def name(self) -> str:
        alpha = f'{self.feature_blend_alpha:.3f}'.rstrip('0').rstrip('.')
        return (
            f'top{self.preserve_top_k}_max{self.max_rank}_'
            f'{self.feature}_a{alpha}'
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Probe M621 atom-interaction bottom-slot admission.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', default='95,98,99')
    parser.add_argument('--max-rank', default='200,300,500')
    parser.add_argument(
        '--feature',
        default='atom_sign_conflict_rate',
        help='Comma-separated atom features to probe.',
    )
    parser.add_argument('--feature-blend-alpha', default='0.05,0.10,0.20,1.0')
    parser.add_argument('--min-recall-gain', type=float, default=1.0e-12)
    parser.add_argument('--min-map-gain', type=float, default=1.0e-12)
    parser.add_argument('--max-ndcg-regression', type=float, default=0.0)
    parser.add_argument('--max-mrr-regression', type=float, default=0.001)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not result:
        raise ValueError('expected at least one integer')
    return result


def parse_floats(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not result:
        raise ValueError('expected at least one float')
    return result


def parse_features(value: str) -> list[str]:
    result = [item.strip() for item in value.split(',') if item.strip()]
    if not result:
        raise ValueError('expected at least one feature')
    unknown = sorted(set(result) - set(ATOM_FEATURES))
    if unknown:
        raise ValueError(f'unknown atom features: {unknown}')
    return result


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    for value in parse_ints(args.preserve_top_k):
        if value < 0 or value > 100:
            raise ValueError('--preserve-top-k values must be in [0, 100]')
    for value in parse_ints(args.max_rank):
        if value <= 100:
            raise ValueError('--max-rank values must be > 100')
    for value in parse_floats(args.feature_blend_alpha):
        if not 0.0 <= value <= 1.0:
            raise ValueError('--feature-blend-alpha values must be in [0, 1]')
    parse_features(args.feature)


def fused_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'fused_rank') or 1_000_000_000


def baseline_ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (fused_rank(row), str(row['doc_id'])))


def max_requested_rank(args: argparse.Namespace) -> int:
    return max(parse_ints(args.max_rank))


def mean_metric(rows: list[dict[str, float]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def dataset_groups(
    *,
    atom_root: Path,
    dataset: str,
    gap_path: Path,
    max_rank: int,
) -> list[dict[str, Any]]:
    rows = [
        row
        for row in iter_jsonl(gap_path)
        if row.get('candidate_present') is not False
    ]
    query_ids = {str(row['query_id']) for row in rows}
    window_doc_ids = {
        str(row['doc_id'])
        for row in rows
        if fused_rank(row) <= max_rank
    }
    dataset_root = atom_root / dataset
    query_maps = load_atom_maps(
        dataset_root / 'queries.p1_atoms.jsonl',
        ids=query_ids,
    )
    doc_maps = load_atom_maps(
        dataset_root / 'documents.p1_atoms.jsonl',
        ids=window_doc_ids,
    )
    for row in rows:
        if fused_rank(row) > max_rank:
            continue
        features = example_features(
            row,
            doc_maps=doc_maps,
            query_maps=query_maps,
        )
        row['_m621_atom_features'] = features or {}

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['query_id'])].append(row)

    groups = []
    for query_id, group_rows in sorted(grouped.items()):
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 0.0)
            for row in group_rows
            if int(row.get('label') or 0) > 0
        }
        groups.append({
            'candidate_doc_ids': {str(row['doc_id']) for row in group_rows},
            'dataset': dataset,
            'qrels': qrels,
            'query_id': query_id,
            'rows': group_rows,
        })
    return groups


def load_groups(args: argparse.Namespace) -> list[dict[str, Any]]:
    groups = []
    max_rank = max_requested_rank(args)
    for path in gap_paths(args.gap_root):
        dataset = dataset_from_gap_path(path)
        dataset_root = args.atom_root / dataset
        if not dataset_root.exists():
            continue
        groups.extend(dataset_groups(
            atom_root=args.atom_root,
            dataset=dataset,
            gap_path=path,
            max_rank=max_rank,
        ))
    return groups


def baseline_scores(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([-float(fused_rank(row)) for row in rows], dtype=np.float64)


def atom_scores(
    rows: list[dict[str, Any]],
    *,
    config: AtomAdmissionConfig,
) -> np.ndarray:
    values = np.asarray([
        float(row.get('_m621_atom_features', {}).get(config.feature, 0.0))
        for row in rows
    ], dtype=np.float64)
    if config.feature_blend_alpha >= 1.0:
        return values
    if config.feature_blend_alpha <= 0.0:
        return baseline_scores(rows)
    return (
        config.feature_blend_alpha * zscores(values)
        + (1.0 - config.feature_blend_alpha) * zscores(baseline_scores(rows))
    )


def admitted_ranked(
    rows: list[dict[str, Any]],
    *,
    config: AtomAdmissionConfig | None,
) -> list[dict[str, Any]]:
    baseline = baseline_ranked(rows)
    if config is None:
        return baseline
    preserve_count = min(config.preserve_top_k, len(baseline))
    slot_count = max(0, 100 - preserve_count)
    if slot_count <= 0:
        return baseline
    head = baseline[:preserve_count]
    head_ids = {str(row['doc_id']) for row in head}
    eligible = [
        row
        for row in baseline[preserve_count:]
        if fused_rank(row) <= config.max_rank
    ]
    scores = atom_scores(eligible, config=config)
    admitted = [
        row
        for _score, row in sorted(
            zip(scores, eligible, strict=True),
            key=lambda item: (
                -float(item[0]),
                fused_rank(item[1]),
                str(item[1]['doc_id']),
            ),
        )[:slot_count]
    ]
    admitted_ids = {str(row['doc_id']) for row in admitted}
    remainder = [
        row
        for row in baseline[preserve_count:]
        if (
            str(row['doc_id']) not in head_ids
            and str(row['doc_id']) not in admitted_ids
        )
    ]
    return head + admitted + remainder


def evaluate(
    groups: list[dict[str, Any]],
    *,
    config: AtomAdmissionConfig | None,
) -> dict[str, Any]:
    per_query = []
    for group in groups:
        ranked = admitted_ranked(group['rows'], config=config)
        metrics = metrics_for_query(
            [str(row['doc_id']) for row in ranked],
            group['qrels'],
            group['candidate_doc_ids'],
        )
        per_query.append({
            'dataset': group['dataset'],
            'metrics': metrics,
            'query_id': group['query_id'],
        })
    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in METRICS
    }
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_query:
        by_dataset[row['dataset']].append(row['metrics'])
    return {
        'dataset_macro': {
            dataset: {
                key: mean_metric(metrics, key)
                for key in METRICS
            }
            for dataset, metrics in sorted(by_dataset.items())
        },
        'macro': macro,
        'query_count': len(per_query),
    }


def delta(candidate: dict[str, Any], baseline: dict[str, Any], key: str) -> float:
    return float(candidate['macro'][key]) - float(baseline['macro'][key])


def accepted(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> bool:
    if delta(candidate, baseline, 'recall_at_100') < args.min_recall_gain:
        return False
    if delta(candidate, baseline, 'map_at_100') < args.min_map_gain:
        return False
    if delta(candidate, baseline, 'ndcg_at_10') < -args.max_ndcg_regression:
        return False
    if delta(candidate, baseline, 'mrr_at_20') < -args.max_mrr_regression:
        return False
    return True


def config_score(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> tuple[float, float, float, float]:
    return (
        delta(candidate, baseline, 'recall_at_100'),
        delta(candidate, baseline, 'map_at_100'),
        delta(candidate, baseline, 'ndcg_at_10'),
        delta(candidate, baseline, 'mrr_at_20'),
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    lines = [
        '# M621 / Atom-Interaction Windowed Admission Probe',
        '',
        f"- Query count: `{payload['baseline']['query_count']}`",
        f"- Configs tested: `{len(payload['configs'])}`",
        f"- Accepted configs: `{len(payload['accepted_configs'])}`",
        '',
        '## Best Config',
        '',
    ]
    best = payload.get('best')
    if best:
        metrics = best['metrics']['macro']
        lines.extend([
            f"- Name: `{best['name']}`",
            f"- Feature: `{best['config']['feature']}`",
            f"- Preserve top-k: `{best['config']['preserve_top_k']}`",
            f"- Max rank: `{best['config']['max_rank']}`",
            f"- Feature blend alpha: `{best['config']['feature_blend_alpha']}`",
            '',
            '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
            (
                f"| `baseline` | {baseline['ndcg_at_10']:.6f} | "
                f"{baseline['map_at_100']:.6f} | "
                f"{baseline['recall_at_100']:.6f} | "
                f"{baseline['mrr_at_20']:.6f} | "
                f"{baseline['candidate_upper_bound']:.6f} |"
            ),
            (
                f"| `m621` | {metrics['ndcg_at_10']:.6f} | "
                f"{metrics['map_at_100']:.6f} | "
                f"{metrics['recall_at_100']:.6f} | "
                f"{metrics['mrr_at_20']:.6f} | "
                f"{metrics['candidate_upper_bound']:.6f} |"
            ),
            '',
            '| Metric | Delta |',
            '| --- | ---: |',
        ])
        for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20'):
            lines.append(
                f"| {key} | {metrics[key] - baseline[key]:+.6f} |"
            )

        lines.extend([
            '',
            '## Best Per-Dataset Deltas',
            '',
            '| Dataset | dMAP@100 | dRecall@100 |',
            '| --- | ---: | ---: |',
        ])
        for dataset, metrics in best['metrics']['dataset_macro'].items():
            base = payload['baseline']['dataset_macro'][dataset]
            map_delta = metrics['map_at_100'] - base['map_at_100']
            recall_delta = metrics['recall_at_100'] - base['recall_at_100']
            if abs(map_delta) < 1.0e-12 and abs(recall_delta) < 1.0e-12:
                continue
            lines.append(
                f"| `{dataset}` | {map_delta:+.6f} | {recall_delta:+.6f} |"
            )
    else:
        lines.append('No accepted config.')

    lines.extend([
        '',
        '## Accepted Configs',
        '',
        '| Name | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for item in payload['accepted_configs']:
        metrics = item['metrics']['macro']
        lines.append(
            f"| `{item['name']}` | "
            f"{metrics['ndcg_at_10'] - baseline['ndcg_at_10']:+.6f} | "
            f"{metrics['map_at_100'] - baseline['map_at_100']:+.6f} | "
            f"{metrics['recall_at_100'] - baseline['recall_at_100']:+.6f} | "
            f"{metrics['mrr_at_20'] - baseline['mrr_at_20']:+.6f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def configs_from_args(args: argparse.Namespace) -> list[AtomAdmissionConfig]:
    return [
        AtomAdmissionConfig(
            feature=feature,
            feature_blend_alpha=feature_blend_alpha,
            max_rank=max_rank,
            preserve_top_k=preserve_top_k,
        )
        for feature in parse_features(args.feature)
        for preserve_top_k in parse_ints(args.preserve_top_k)
        for max_rank in parse_ints(args.max_rank)
        for feature_blend_alpha in parse_floats(args.feature_blend_alpha)
        if preserve_top_k < max_rank
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm621_atom_windowed_admission.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm621_atom_windowed_admission.md'
    )
    groups = load_groups(args)
    baseline = evaluate(groups, config=None)
    results = []
    accepted_results = []
    for config in configs_from_args(args):
        metrics = evaluate(groups, config=config)
        item = {
            'accepted': accepted(metrics, baseline, args=args),
            'config': {
                'feature': config.feature,
                'feature_blend_alpha': config.feature_blend_alpha,
                'max_rank': config.max_rank,
                'preserve_top_k': config.preserve_top_k,
            },
            'metrics': metrics,
            'name': config.name,
        }
        results.append(item)
        if item['accepted']:
            accepted_results.append(item)

    best = None
    if accepted_results:
        best = max(
            accepted_results,
            key=lambda item: config_score(item['metrics'], baseline),
        )
    payload = {
        'accepted_configs': accepted_results,
        'baseline': baseline,
        'best': best,
        'configs': results,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'input': {
            'atom_root': str(args.atom_root),
            'gap_root': str(args.gap_root),
        },
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'accepted_configs': len(payload['accepted_configs']),
        'best': None if payload['best'] is None else payload['best']['name'],
        'output_root': str(args.output_root),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
