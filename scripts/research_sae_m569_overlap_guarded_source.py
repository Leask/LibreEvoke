#!/usr/bin/env python3
"""Build an explicit overlap-guarded source from M551-family runs.

M568 showed that a qrels-free dense-overlap fallback can remove much of the
M566 early-rank instability.  M569 turns that analysis into a reusable result
artifact: every input run gets an added source whose task-level payload is the
learned M551-family source only when it preserves dense top-100 overlap versus
``dense_topk128_sparse``.  Otherwise the source falls back to the dense-topk
baseline for that task.

The gate decision does not inspect qrels metrics.  Qrels are only used because
the input result files already contain held-out evaluation metrics, which are
aggregated after source selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
from pathlib import Path
from typing import Any


BASELINE_SOURCES = {
    'dense_topk128_sparse',
    'exact_dense_teacher',
    'm549_band128_512_sparse',
    'm549_tail128_1p04_sparse',
}
DEFAULT_GUARDED_SOURCE = 'm569_overlap_guarded_m551'
PRIMARY_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'dense_overlap_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Create M569 overlap-guarded source artifacts.',
    )
    parser.add_argument(
        '--inputs',
        nargs='+',
        type=Path,
        required=True,
        help='M551-family JSON result files.',
    )
    parser.add_argument(
        '--baseline-source',
        default='dense_topk128_sparse',
        help='Fallback source and overlap comparator.',
    )
    parser.add_argument(
        '--model-source',
        default=None,
        help='Learned source name.  If omitted, infer the first non-baseline.',
    )
    parser.add_argument(
        '--guarded-source',
        default=DEFAULT_GUARDED_SOURCE,
        help='Name of the added guarded source.',
    )
    parser.add_argument(
        '--min-overlap-delta',
        type=float,
        default=0.0,
        help='Minimum learned-vs-baseline dense-overlap delta to accept.',
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument(
        '--guarded-output-dir',
        type=Path,
        default=None,
        help='Directory for per-input JSON files with the guarded source added.',
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def safe_name(value: str) -> str:
    value = re.sub(r'[^A-Za-z0-9_.-]+', '_', value)
    return value.strip('_') or 'run'


def mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def source_metric(source: dict[str, Any], metric: str) -> float:
    if metric == 'dense_overlap_at_100':
        if 'teacher_overlap' in source:
            return float(source['teacher_overlap']['overlap_at_100'])
        if metric in source:
            return float(source[metric])
    if metric == 'fanout_touched_ratio':
        return float(source['fanout']['mean_touched_ratio'])
    if 'metrics' in source and metric in source['metrics']:
        return float(source['metrics'][metric])
    return float(source[metric])


def infer_model_source(
    sources: dict[str, Any],
    *,
    baseline_source: str,
    requested_source: str | None,
) -> str:
    if requested_source is not None:
        if requested_source not in sources:
            raise KeyError(f'model source not found: {requested_source}')
        return requested_source
    for name in sources:
        if name == baseline_source:
            continue
        if name not in BASELINE_SOURCES:
            return name
    raise ValueError('no learned model source found')


def source_macro(
    units: list[dict[str, Any]],
    *,
    source_name: str,
) -> dict[str, Any]:
    values = {metric: [] for metric in PRIMARY_METRICS}
    fanout_ratios: list[float] = []
    ndcg_deltas: list[float] = []
    recall_deltas: list[float] = []
    for unit in units:
        source = unit['sources'][source_name]
        exact = unit['sources'].get('exact_dense_teacher')
        for metric in PRIMARY_METRICS:
            values[metric].append(source_metric(source, metric))
        fanout_ratios.append(source_metric(source, 'fanout_touched_ratio'))
        if exact is not None:
            ndcg_deltas.append(
                source_metric(source, 'ndcg_at_10')
                - source_metric(exact, 'ndcg_at_10'),
            )
            recall_deltas.append(
                source_metric(source, 'recall_at_100')
                - source_metric(exact, 'recall_at_100'),
            )
    return {
        'delta_ndcg_vs_exact': round(mean(ndcg_deltas), 6),
        'delta_recall_vs_exact': round(mean(recall_deltas), 6),
        'dense_overlap_at_100': round(mean(values['dense_overlap_at_100']), 6),
        'fanout_touched_ratio': round(mean(fanout_ratios), 6),
        'map_at_100': round(mean(values['map_at_100']), 6),
        'mrr_at_20': round(mean(values['mrr_at_20']), 6),
        'ndcg_at_10': round(mean(values['ndcg_at_10']), 6),
        'recall_at_100': round(mean(values['recall_at_100']), 6),
        'tasks': len(units),
    }


def add_guarded_source(
    payload: dict[str, Any],
    *,
    baseline_source: str,
    model_source: str | None,
    guarded_source: str,
    min_overlap_delta: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    guarded_payload = copy.deepcopy(payload)
    task_rows = []
    for unit in guarded_payload['units']:
        sources = unit['sources']
        if baseline_source not in sources:
            raise KeyError(f'baseline source not found: {baseline_source}')
        learned_name = infer_model_source(
            sources,
            baseline_source=baseline_source,
            requested_source=model_source,
        )
        baseline = sources[baseline_source]
        learned = sources[learned_name]
        overlap_delta = (
            source_metric(learned, 'dense_overlap_at_100')
            - source_metric(baseline, 'dense_overlap_at_100')
        )
        accepted = overlap_delta >= min_overlap_delta
        selected_name = learned_name if accepted else baseline_source
        selected = copy.deepcopy(sources[selected_name])
        selected['m569_gate'] = {
            'accepted_model': accepted,
            'baseline_source': baseline_source,
            'decision_signal': 'dense_overlap_at_100',
            'fallback_reason': None if accepted else 'overlap_regression',
            'guarded_source': guarded_source,
            'min_overlap_delta': min_overlap_delta,
            'model_source': learned_name,
            'overlap_delta': overlap_delta,
            'selected_source': selected_name,
        }
        sources[guarded_source] = selected
        row: dict[str, Any] = {
            'accepted': accepted,
            'baseline_source': baseline_source,
            'model_source': learned_name,
            'overlap_delta': overlap_delta,
            'selected_source': selected_name,
            'task': unit['task'],
        }
        for metric in PRIMARY_METRICS:
            base_value = source_metric(baseline, metric)
            model_value = source_metric(learned, metric)
            guarded_value = source_metric(selected, metric)
            row[f'model_delta_{metric}'] = model_value - base_value
            row[f'guarded_delta_{metric}'] = guarded_value - base_value
            row[f'guarded_value_{metric}'] = guarded_value
        task_rows.append(row)
    guarded_payload.setdefault('config', {})
    guarded_payload['config']['m569_overlap_guard'] = {
        'baseline_source': baseline_source,
        'decision_signal': 'dense_overlap_at_100',
        'guarded_source': guarded_source,
        'min_overlap_delta': min_overlap_delta,
        'model_source': model_source,
        'qrels_free_decision': True,
    }
    guarded_payload.setdefault('summary', {}).setdefault('source_macro', {})
    guarded_payload['summary']['source_macro'][guarded_source] = source_macro(
        guarded_payload['units'],
        source_name=guarded_source,
    )
    seed = guarded_payload.get('config', {}).get('seed')
    seed_row = {
        'accepted_tasks': [
            row['task'] for row in task_rows if row['accepted']
        ],
        'fallback_tasks': [
            row['task'] for row in task_rows if not row['accepted']
        ],
        'macro': {
            'baseline': source_macro(
                guarded_payload['units'],
                source_name=baseline_source,
            ),
            'guarded': source_macro(
                guarded_payload['units'],
                source_name=guarded_source,
            ),
            'model': source_macro(
                guarded_payload['units'],
                source_name=task_rows[0]['model_source'],
            ),
        },
        'seed': seed,
        'task_rows': task_rows,
    }
    return guarded_payload, seed_row


def macro_delta(seed_row: dict[str, Any], source: str, metric: str) -> float:
    return (
        float(seed_row['macro'][source][metric])
        - float(seed_row['macro']['baseline'][metric])
    )


def aggregate_summary(seed_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        'guarded': {},
        'model': {},
    }
    for source in ('model', 'guarded'):
        for metric in PRIMARY_METRICS:
            summary[source][metric] = mean(
                [macro_delta(row, source, metric) for row in seed_rows],
            )
    summary['gate'] = {
        'accepted_tasks': sum(len(row['accepted_tasks']) for row in seed_rows),
        'fallback_tasks': sum(len(row['fallback_tasks']) for row in seed_rows),
        'negative_mrr_fallbacks': sum(
            1
            for row in seed_rows
            for task in row['task_rows']
            if not task['accepted'] and task['model_delta_mrr_at_20'] < 0.0
        ),
        'negative_ndcg_fallbacks': sum(
            1
            for row in seed_rows
            for task in row['task_rows']
            if not task['accepted'] and task['model_delta_ndcg_at_10'] < 0.0
        ),
    }
    return summary


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M569 Overlap-Guarded M551 Source',
        '',
        'M569 converts the M568 conservative-overlap analysis into explicit',
        'guarded result artifacts.  For each task/seed, the added source uses',
        'the learned M551-family source only when its `dense_overlap_at_100`',
        'does not regress against `dense_topk128_sparse`; otherwise it falls',
        'back to `dense_topk128_sparse` for that task.',
        '',
        'The gate decision is qrels-free.  Held-out qrels metrics are only',
        'aggregated after the source has been selected.',
        '',
        '## Mean Delta vs Dense Top128 Sparse',
        '',
        '| Source | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dOverlap@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in ('model', 'guarded'):
        values = [payload['summary'][source][metric] for metric in PRIMARY_METRICS]
        label = 'M551 learned' if source == 'model' else 'M569 guarded'
        lines.append(
            f'| {label} | '
            + ' | '.join(f'{value:+.6f}' for value in values)
            + ' |'
        )
    gate = payload['summary']['gate']
    lines.extend([
        '',
        '## Gate Summary',
        '',
        f"- accepted task-seed cells: `{gate['accepted_tasks']}`",
        f"- fallback task-seed cells: `{gate['fallback_tasks']}`",
        f"- fallback cells with learned MRR regression: "
        f"`{gate['negative_mrr_fallbacks']}`",
        f"- fallback cells with learned NDCG regression: "
        f"`{gate['negative_ndcg_fallbacks']}`",
        '',
        '## Seed Macro Deltas',
        '',
        '| Seed | Source | dNDCG@10 | dMAP@100 | dRecall@100 | dMRR@20 | dOverlap@100 |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for seed_row in payload['seeds']:
        for source in ('model', 'guarded'):
            values = [
                macro_delta(seed_row, source, metric)
                for metric in PRIMARY_METRICS
            ]
            label = 'M551 learned' if source == 'model' else 'M569 guarded'
            lines.append(
                f"| {seed_row['seed']} | {label} | "
                + ' | '.join(f'{value:+.6f}' for value in values)
                + ' |'
            )
    lines.extend([
        '',
        '## Gate Decisions',
        '',
        '| Seed | Accepted Tasks | Fallback Tasks |',
        '| ---: | --- | --- |',
    ])
    for seed_row in payload['seeds']:
        accepted = ', '.join(seed_row['accepted_tasks']) or '-'
        fallback = ', '.join(seed_row['fallback_tasks']) or '-'
        lines.append(f"| {seed_row['seed']} | {accepted} | {fallback} |")
    lines.extend([
        '',
        '## Generated Guarded Result Files',
        '',
    ])
    for artifact in payload['artifacts']['guarded_results']:
        lines.append(f"- `{artifact}`")
    lines.extend([
        '',
        '## Interpretation',
        '',
        'M569 is the current production-shaped successor to M551/M566.  It does',
        'not claim the learned source is safe everywhere; it makes safety',
        'explicit by retaining dense-topk behavior on task-seed cells where the',
        'teacher-overlap surface detects regression.  If the next BEIR8 run',
        'keeps the same positive NDCG/MAP/Recall/MRR profile, this line should',
        'be promoted ahead of further pairwise or frozen-LM judge probes.',
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    args = parse_args()
    seed_rows = []
    guarded_paths = []
    for input_path in args.inputs:
        payload = read_json(input_path)
        guarded_payload, seed_row = add_guarded_source(
            payload,
            baseline_source=args.baseline_source,
            model_source=args.model_source,
            guarded_source=args.guarded_source,
            min_overlap_delta=args.min_overlap_delta,
        )
        seed_rows.append(seed_row)
        if args.guarded_output_dir is not None:
            output_path = (
                args.guarded_output_dir
                / f'{safe_name(input_path.stem)}__{args.guarded_source}.json'
            )
            write_json(output_path, guarded_payload)
            guarded_paths.append(str(output_path))
    output_payload = {
        'artifacts': {
            'guarded_results': guarded_paths,
        },
        'config': {
            'baseline_source': args.baseline_source,
            'decision_signal': 'dense_overlap_at_100',
            'guarded_source': args.guarded_source,
            'inputs': [str(path) for path in args.inputs],
            'min_overlap_delta': args.min_overlap_delta,
            'model_source': args.model_source,
            'qrels_free_decision': True,
        },
        'seeds': seed_rows,
        'summary': aggregate_summary(seed_rows),
    }
    write_json(args.output_json, output_payload)
    render_markdown(args.output_md, output_payload)


if __name__ == '__main__':
    main()
