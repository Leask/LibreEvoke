#!/usr/bin/env python3
"""Train M692 recall-bearing atom proposal from M691 teacher expansions.

M691 showed that a retrieval-teacher oracle can cross a small number of
top100 boundaries while preserving the dense/P1 top95 head. M692 tests whether
that oracle can be turned into an inference-compatible atom proposal model.

The script deliberately reuses the M686 native atom feature and evaluation path.
Only the teacher source changes:

* rank_safe_accepted: learn all M691 rank-safe accepted oracle updates.
* rank_safe_recall: learn only M691 rank-safe accepted rows that improve
  Recall@100.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import parse_csv
from audit_m683_support_safe_boundary_crossing import grouped_teacher_events
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m684_query_local_safe_selector import delta_row
from train_m684_query_local_safe_selector import gate_eval_stats
from train_m684_query_local_safe_selector import metric_row
from train_m684_query_local_safe_selector import train_gate
from train_m686_atom_delta_compiler import collect_atom_rows
from train_m686_atom_delta_compiler import collect_gate_rows
from train_m686_atom_delta_compiler import evaluate_dataset
from train_m686_atom_delta_compiler import train_atom_model
from train_m686_atom_delta_compiler import DEFAULT_TEACHER_EVENTS


DEFAULT_M691_SUMMARY = (
    Path('runs/m691_retrieval_teacher_proposal_expansion_all_v1')
    / 'm691_summary.json'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m692_recall_bearing_atom_proposal_v1')

TARGET_MODES = ('rank_safe_accepted', 'rank_safe_recall')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M692 recall-bearing atom proposal from M691.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--m691-summary', type=Path, default=DEFAULT_M691_SUMMARY)
    parser.add_argument('--teacher-events', type=Path, default=DEFAULT_TEACHER_EVENTS)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--target-modes', default=','.join(TARGET_MODES))
    parser.add_argument('--m691-mode', default='all')
    parser.add_argument('--metric-tolerance', type=float, default=1.0e-12)
    parser.add_argument('--top95-floor', type=float, default=0.997)
    parser.add_argument('--split-buckets', type=int, default=5)
    parser.add_argument('--holdout-bucket', type=int, default=0)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--selected-atom-count', type=int, default=8)
    parser.add_argument('--expansion-scale', type=float, default=0.05)
    parser.add_argument('--shared-boost', type=float, default=1.15)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-events-per-query', type=int, default=6)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=96)
    parser.add_argument('--max-negative-atoms-per-query', type=int, default=64)
    parser.add_argument('--gate-threshold', type=float, default=0.5)
    parser.add_argument('--gate-threshold-mode', choices=('fixed', 'f05'),
                        default='f05')
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--limit-oracle-rows', type=int, default=0)
    return parser.parse_args()


def load_m691_oracle_rows(
    path: Path,
    *,
    datasets: set[str],
    mode: str,
) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    mode_payload = payload['modes'][mode]
    rows = []
    for dataset in mode_payload['dataset_rows']:
        for row in dataset['oracle_rows']:
            if str(row['dataset']) in datasets:
                rows.append(row)
    return rows


def row_metric_delta(row: dict[str, Any], source: str) -> dict[str, float]:
    return metric_delta(row['baseline']['metrics'], row[source]['metrics'])


def is_rank_safe_accepted(row: dict[str, Any]) -> bool:
    choice = row.get('rank_safe_oracle') or {}
    return bool(choice.get('accepted'))


def is_recall_bearing(
    row: dict[str, Any],
    *,
    tolerance: float,
    top95_floor: float,
) -> bool:
    choice = row.get('rank_safe_oracle') or {}
    if not bool(choice.get('accepted')):
        return False
    if float(choice.get('top95_overlap', 1.0)) < top95_floor:
        return False
    delta = row_metric_delta(row, 'rank_safe_oracle')
    return float(delta['recall_at_100']) > tolerance


def rewrite_oracle_rows_for_target(
    rows: list[dict[str, Any]],
    *,
    mode: str,
    tolerance: float,
    top95_floor: float,
) -> list[dict[str, Any]]:
    rewritten = []
    for row in rows:
        copied = copy.deepcopy(row)
        keep = False
        if mode == 'rank_safe_accepted':
            keep = is_rank_safe_accepted(row)
        elif mode == 'rank_safe_recall':
            keep = is_recall_bearing(
                row,
                tolerance=tolerance,
                top95_floor=top95_floor,
            )
        else:
            raise ValueError(f'unknown M692 target mode: {mode}')
        if not keep:
            copied['rank_safe_oracle'] = {
                'accepted': False,
                'source': 'm692_negative',
            }
        rewritten.append(copied)
    return rewritten


def split_name(
    args: argparse.Namespace,
    *,
    dataset: str,
    query_id: str,
) -> str:
    from train_m684_query_local_safe_selector import split_for_query

    return split_for_query(args, dataset=dataset, query_id=query_id)


def target_density_stats(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    *,
    mode: str,
) -> dict[str, Any]:
    counters: Counter[str] = Counter()
    variants: Counter[str] = Counter()
    by_dataset: dict[str, Counter[str]] = {}
    for row in rows:
        dataset = str(row['dataset'])
        query_id = str(row['query_id'])
        split = split_name(args, dataset=dataset, query_id=query_id)
        by_dataset.setdefault(dataset, Counter())
        counters['rows'] += 1
        counters[f'{split}_rows'] += 1
        by_dataset[dataset]['rows'] += 1
        by_dataset[dataset][f'{split}_rows'] += 1
        accepted = is_rank_safe_accepted(row)
        recall = is_recall_bearing(
            row,
            tolerance=args.metric_tolerance,
            top95_floor=args.top95_floor,
        )
        target = accepted if mode == 'rank_safe_accepted' else recall
        counters['rank_safe_accepted_rows'] += int(accepted)
        counters['rank_safe_recall_rows'] += int(recall)
        counters['target_rows'] += int(target)
        counters[f'{split}_target_rows'] += int(target)
        by_dataset[dataset]['target_rows'] += int(target)
        by_dataset[dataset][f'{split}_target_rows'] += int(target)
        if target:
            variant = str((row.get('rank_safe_oracle') or {}).get('variant'))
            variants[variant] += 1
    return {
        'by_dataset': {
            dataset: dict(counts)
            for dataset, counts in sorted(by_dataset.items())
        },
        'counts': dict(counters),
        'target_mode': mode,
        'variants': dict(variants),
    }


def limit_oracle_rows(
    rows: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    if limit <= 0:
        return rows
    positives = [row for row in rows if is_rank_safe_accepted(row)]
    negatives = [row for row in rows if not is_rank_safe_accepted(row)]
    selected = positives[:limit]
    selected.extend(negatives[:max(0, limit - len(selected))])
    return selected


def robust_aggregate_dataset_rows(
    dataset_rows: list[dict[str, Any]],
    *,
    surface_name: str,
) -> dict[str, Any]:
    selected = [
        row[surface_name]
        for row in dataset_rows
        if int(row[surface_name]['baseline'].get('query_count', 0)) > 0
    ]
    total = sum(int(row['baseline']['query_count']) for row in selected)
    if total <= 0:
        return {
            'baseline': {'query_count': 0},
            'sources': {},
        }
    source_names = sorted({
        source for row in selected for source in row['sources']
    })

    def weighted_baseline() -> dict[str, Any]:
        summary = {
            key: sum(
                float(row['baseline'][key])
                * int(row['baseline']['query_count'])
                for row in selected
            ) / total
            for key in METRIC_KEYS
        }
        summary['gate_apply_rate'] = 0.0
        summary['mean_gate_score'] = 0.0
        summary['mean_top95_overlap'] = 1.0
        summary['query_count'] = total
        return summary

    def weighted_source(source: str) -> dict[str, Any]:
        rows = [
            row['sources'][source]['summary']
            for row in selected
            if source in row['sources']
        ]
        source_total = sum(int(row['query_count']) for row in rows)
        if source_total <= 0:
            return {'query_count': 0}
        summary = {
            key: sum(
                float(row[key]) * int(row['query_count'])
                for row in rows
            ) / source_total
            for key in METRIC_KEYS
        }
        for key in ('gate_apply_rate', 'mean_gate_score', 'mean_top95_overlap'):
            summary[key] = sum(
                float(row.get(key, 0.0)) * int(row['query_count'])
                for row in rows
            ) / source_total
        summary['query_count'] = source_total
        return summary

    baseline = weighted_baseline()
    sources = {}
    for source in source_names:
        summary = weighted_source(source)
        if int(summary.get('query_count', 0)) <= 0:
            continue
        sources[source] = {
            'delta_vs_baseline': metric_delta(baseline, summary),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'sources': sources,
    }


def run_target(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    datasets: list[str],
    events_by_dataset: dict[str, dict[str, list[dict[str, Any]]]],
    mode: str,
    oracle_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    target_rows = rewrite_oracle_rows_for_target(
        oracle_rows,
        mode=mode,
        tolerance=args.metric_tolerance,
        top95_floor=args.top95_floor,
    )
    target_rows = limit_oracle_rows(target_rows, limit=args.limit_oracle_rows)
    atom_rows, atom_collect_stats = collect_atom_rows(
        conn,
        args=args,
        events_by_dataset=events_by_dataset,
        oracle_rows=target_rows,
    )
    atom_model, atom_stats = train_atom_model(atom_rows)
    gate_train_rows, gate_holdout_rows, gate_collect_stats = collect_gate_rows(
        conn,
        args=args,
        atom_model=atom_model,
        oracle_rows=target_rows,
    )
    gate_model, gate_train_stats = train_gate(
        gate_train_rows,
        threshold=args.gate_threshold,
        threshold_mode=args.gate_threshold_mode,
    )
    gate_holdout_stats = gate_eval_stats(gate_model, gate_holdout_rows)
    dataset_rows = [
        evaluate_dataset(
            conn,
            args=args,
            atom_model=atom_model,
            dataset=dataset,
            gate_model=gate_model,
        )
        for dataset in datasets
    ]
    return {
        'atom_collect_stats': atom_collect_stats,
        'atom_stats': atom_stats,
        'dataset_rows': dataset_rows,
        'gate_collect_stats': gate_collect_stats,
        'gate_holdout_stats': gate_holdout_stats,
        'gate_train_stats': gate_train_stats,
        'surfaces': {
            'full': robust_aggregate_dataset_rows(
                dataset_rows,
                surface_name='full',
            ),
            'holdout': robust_aggregate_dataset_rows(
                dataset_rows,
                surface_name='holdout',
            ),
        },
        'target_density': target_density_stats(args, target_rows, mode=mode),
    }


def target_decision(name: str, result: dict[str, Any]) -> str:
    holdout = result['surfaces']['holdout']
    full = result['surfaces']['full']
    all_row = holdout['sources'].get('atom_delta_all')
    gated = holdout['sources'].get('atom_delta_gate')
    if not all_row:
        return f'Reject {name}: no atom_delta_all holdout surface.'
    all_delta = all_row['delta_vs_baseline']
    if all_row['summary']['mean_top95_overlap'] < 0.997:
        return f'Reject {name}: atom_delta_all violates top95 floor.'
    if (
        all_delta['recall_at_100'] > 0.0
        and all_delta['map_at_100'] >= -1.0e-12
    ):
        return (
            f'{name} has a positive ungated holdout signal. Promote it to '
            'broader native validation before changing the teacher.'
        )
    if gated and gated['delta_vs_baseline']['recall_at_100'] > 0.0:
        return (
            f'{name} only works with a learned gate. Keep as diagnostic; do '
            'not promote without broader gate validation.'
        )
    full_delta = full['sources']['atom_delta_all']['delta_vs_baseline']
    if full_delta['recall_at_100'] > 0.0:
        return (
            f'{name} has full-surface lift but no holdout lift. Treat as '
            'overfit to current M691 teacher rows.'
        )
    return (
        f'Reject {name}: M691 oracle rows are not yet learnable by the current '
        'native atom proposal model.'
    )


def interpretation(payload: dict[str, Any]) -> str:
    decisions = payload['target_decisions']
    if any('Promote' in text for text in decisions.values()):
        return (
            'M692 found an inference-compatible target with holdout lift. '
            'Next step is broader native validation, not a new teacher.'
        )
    if any('only works with a learned gate' in text for text in decisions.values()):
        return (
            'M692 did not find a clean ungated proposal, but the target remains '
            'partly learnable. Next step should audit gate generalization.'
        )
    return (
        'M692 does not transfer M691 oracle gains into the current atom proposal '
        'model. The bottleneck is proposal-source/teacher coverage, so the next '
        'useful move is larger corpus-derived retrieval teacher generation, '
        'not more admission-gate tuning.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M692 Recall-Bearing Atom Proposal',
        '',
        (
            'M692 turns M691 retrieval-teacher oracle rows into atom-level '
            'training targets, then evaluates the resulting proposals through '
            'the native shared15 path.'
        ),
        '',
        '## M691 Target Density',
        '',
    ]
    for name, result in payload['targets'].items():
        density = result['target_density']
        counts = density['counts']
        lines.extend([
            f'### `{name}`',
            '',
            f"- Rows: `{counts.get('rows', 0)}`",
            f"- Target rows: `{counts.get('target_rows', 0)}`",
            f"- Train target rows: `{counts.get('train_target_rows', 0)}`",
            f"- Holdout target rows: `{counts.get('holdout_target_rows', 0)}`",
            f"- Atom train rows: `{result['atom_stats']['row_count']}`",
            f"- Positive atom rows: `{result['atom_stats']['positive_rows']}`",
            f"- Atom train AUC: `{result['atom_stats']['auc']:.6f}`",
            f"- Visible target atoms: "
            f"`{result['atom_collect_stats'].get('visible_target_atoms', 0)}` / "
            f"`{result['atom_collect_stats'].get('target_atoms', 0)}`",
            '',
        ])
    for surface_name in ('full', 'holdout'):
        lines.extend([
            f'## {surface_name.title()} Native Surface',
            '',
            '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | '
            'MRR@20 | CUB | Top95 | Apply rate |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, result in payload['targets'].items():
            surface = result['surfaces'][surface_name]
            lines.append(metric_row(f'{name}:baseline', surface['baseline']))
            for source in (
                'm674',
                'bm25_atom_reference_all',
                'atom_delta_all',
                'atom_delta_gate',
            ):
                row = surface['sources'].get(source)
                if row:
                    lines.append(metric_row(f'{name}:{source}', row['summary']))
            lines.append('')
        lines.extend([
            f'## {surface_name.title()} Delta vs Baseline',
            '',
            '| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | '
            'Top95 | Apply rate |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, result in payload['targets'].items():
            surface = result['surfaces'][surface_name]
            for source in (
                'm674',
                'bm25_atom_reference_all',
                'atom_delta_all',
                'atom_delta_gate',
            ):
                row = surface['sources'].get(source)
                if row:
                    lines.append(delta_row(f'{name}:{source}', row))
            lines.append('')
    lines.extend([
        '## Decisions',
        '',
    ])
    for name, decision in payload['target_decisions'].items():
        lines.append(f'- `{name}`: {decision}')
    lines.extend([
        '',
        '## Conclusion',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    target_modes = parse_csv(args.target_modes)
    unknown = sorted(set(target_modes) - set(TARGET_MODES))
    if unknown:
        raise ValueError(f'unknown target mode(s): {unknown}')
    oracle_rows = load_m691_oracle_rows(
        args.m691_summary,
        datasets=set(datasets),
        mode=args.m691_mode,
    )
    events_by_dataset = grouped_teacher_events(
        args.teacher_events,
        datasets=set(datasets),
        splits={'train', 'holdout'},
    )
    with psycopg.connect(args.dsn) as conn:
        targets = {
            mode: run_target(
                conn,
                args=args,
                datasets=datasets,
                events_by_dataset=events_by_dataset,
                mode=mode,
                oracle_rows=oracle_rows,
            )
            for mode in target_modes
        }
    decisions = {
        name: target_decision(name, result)
        for name, result in targets.items()
    }
    output_json = args.output_json or args.output_root / 'm692_summary.json'
    output_md = args.output_md or args.output_root / 'm692_report.md'
    payload = {
        'config': {
            'datasets': datasets,
            'expansion_scale': args.expansion_scale,
            'm691_mode': args.m691_mode,
            'm691_summary': str(args.m691_summary),
            'metric_tolerance': args.metric_tolerance,
            'selected_atom_count': args.selected_atom_count,
            'target_modes': target_modes,
            'teacher_events': str(args.teacher_events),
            'top95_floor': args.top95_floor,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm692_recall_bearing_atom_proposal_v1',
        'target_decisions': decisions,
        'targets': targets,
    }
    payload['interpretation'] = interpretation(payload)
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
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'target_decisions': payload['target_decisions'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
