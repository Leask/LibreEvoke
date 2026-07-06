#!/usr/bin/env python3
"""Probe M619 bottom-slot admission with a saved M617 model.

M619 does not train a new model.  It tests whether the M617 recovery signal is
useful when applied as conservative top100 admission instead of free reranking.
The policy preserves the head, admits a small number of candidates from a fixed
rank window, then appends the untouched baseline remainder.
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

from apply_m617_recovery_ranker import load_model_json
from train_m617_recovery_ranker import feature_vector
from train_m617_recovery_ranker import metrics_for_query
from train_m617_recovery_ranker import zscores


METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


@dataclass(frozen=True)
class AdmissionConfig:
    preserve_top_k: int
    max_rank: int
    model_blend_alpha: float

    @property
    def name(self) -> str:
        alpha = f'{self.model_blend_alpha:.3f}'.rstrip('0').rstrip('.')
        return f'top{self.preserve_top_k}_max{self.max_rank}_a{alpha}'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Probe M619 M617-model bottom-slot admission.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--model-json', type=Path, required=True)
    parser.add_argument('--preserve-top-k', default='95,98,99')
    parser.add_argument('--max-rank', default='200,300,500,700,1000')
    parser.add_argument('--model-blend-alpha', default='0.05,0.10,0.20')
    parser.add_argument('--min-recall-gain', type=float, default=1.0e-12)
    parser.add_argument('--min-map-gain', type=float, default=1.0e-12)
    parser.add_argument('--max-ndcg-regression', type=float, default=0.0)
    parser.add_argument('--max-mrr-regression', type=float, default=0.001)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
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


def validate_args(args: argparse.Namespace) -> None:
    if not args.model_json.exists():
        raise FileNotFoundError(args.model_json)
    for path in args.input_jsonl:
        if not path.exists():
            raise FileNotFoundError(path)
    for value in parse_ints(args.preserve_top_k):
        if value < 0 or value > 100:
            raise ValueError('--preserve-top-k values must be in [0, 100]')
    for value in parse_ints(args.max_rank):
        if value <= 100:
            raise ValueError('--max-rank values must be > 100')
    for value in parse_floats(args.model_blend_alpha):
        if not 0.0 <= value <= 1.0:
            raise ValueError('--model-blend-alpha values must be in [0, 1]')


def iter_jsonl(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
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


def rank_value(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        rank = int(value)
    except (TypeError, ValueError):
        return None
    return rank if rank > 0 else None


def fused_rank(row: dict[str, Any]) -> int:
    return rank_value(row, 'fused_rank') or 1_000_000_000


def baseline_ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (fused_rank(row), str(row['doc_id'])))


def load_groups(paths: list[Path]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(paths):
        if row.get('candidate_present') is False:
            continue
        grouped[(str(row['dataset']), str(row['query_id']))].append(row)

    groups = []
    for (dataset, query_id), rows in sorted(grouped.items()):
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 0.0)
            for row in rows
            if int(row.get('label') or 0) > 0
        }
        groups.append({
            'candidate_doc_ids': {str(row['doc_id']) for row in rows},
            'dataset': dataset,
            'qrels': qrels,
            'query_id': query_id,
            'rows': rows,
        })
    return groups


def baseline_scores(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([-float(fused_rank(row)) for row in rows], dtype=np.float64)


def admission_scores(
    rows: list[dict[str, Any]],
    *,
    model: Any,
    model_blend_alpha: float,
) -> np.ndarray:
    matrix = np.asarray([feature_vector(row) for row in rows], dtype=np.float64)
    raw = model.decision_function(matrix)
    if model_blend_alpha >= 1.0:
        return raw
    if model_blend_alpha <= 0.0:
        return baseline_scores(rows)
    return (
        model_blend_alpha * zscores(raw)
        + (1.0 - model_blend_alpha) * zscores(baseline_scores(rows))
    )


def admitted_ranked(
    rows: list[dict[str, Any]],
    *,
    config: AdmissionConfig | None,
    model: Any,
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
    scores = admission_scores(
        eligible,
        model=model,
        model_blend_alpha=config.model_blend_alpha,
    )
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


def mean_metric(rows: list[dict[str, float]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def evaluate(
    groups: list[dict[str, Any]],
    *,
    config: AdmissionConfig | None,
    model: Any,
) -> dict[str, Any]:
    per_query = []
    for group in groups:
        ranked = admitted_ranked(
            group['rows'],
            config=config,
            model=model,
        )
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
        '# M619 / M617 Windowed Admission Probe',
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
            f"- Preserve top-k: `{best['config']['preserve_top_k']}`",
            f"- Max rank: `{best['config']['max_rank']}`",
            f"- Alpha: `{best['config']['model_blend_alpha']}`",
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
                f"| `m619` | {metrics['ndcg_at_10']:.6f} | "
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


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    model = load_model_json(args.model_json)
    groups = load_groups(args.input_jsonl)
    baseline = evaluate(groups, config=None, model=model)
    configs = [
        AdmissionConfig(
            preserve_top_k=preserve_top_k,
            max_rank=max_rank,
            model_blend_alpha=model_blend_alpha,
        )
        for preserve_top_k in parse_ints(args.preserve_top_k)
        for max_rank in parse_ints(args.max_rank)
        for model_blend_alpha in parse_floats(args.model_blend_alpha)
        if preserve_top_k < max_rank
    ]

    results = []
    accepted_results = []
    for config in configs:
        metrics = evaluate(groups, config=config, model=model)
        item = {
            'accepted': accepted(metrics, baseline, args=args),
            'config': {
                'max_rank': config.max_rank,
                'model_blend_alpha': config.model_blend_alpha,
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
        'input_jsonl': [str(path) for path in args.input_jsonl],
        'model_json': str(args.model_json),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'accepted_configs': len(payload['accepted_configs']),
        'best': None if payload['best'] is None else payload['best']['name'],
        'output_json': str(args.output_json),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
