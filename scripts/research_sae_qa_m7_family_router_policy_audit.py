#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterable, Sequence


DEFAULT_KS = (20, 50, 100, 200, 400, 800)
DEFAULT_POLICIES = (
    'baseline_m6e',
    'always_rrf',
    'family_delta_guard_100',
    'family_delta_guard_50_100',
    'family_delta_guard_20_50_100',
    'family_gain_only_100',
    'family_no_loss_100',
    'family_no_loss_20_50_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'No-training family guard/router policy audit for QA M7 Stage2. '
            'Consumes B6 paired outcomes and simulates fallback policies.'
        ),
    )
    parser.add_argument('--paired-query-outcomes', type=Path, required=True)
    parser.add_argument('--family-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ks', default=','.join(str(k) for k in DEFAULT_KS))
    parser.add_argument('--ranker', action='append', default=['bm25_scores'])
    parser.add_argument('--budget', action='append', default=['B200', 'B400', 'B800'])
    parser.add_argument('--policy', action='append', default=list(DEFAULT_POLICIES))
    return parser.parse_args()


def parse_ks(raw: str) -> list[int]:
    values = [int(part) for part in raw.split(',') if part.strip()]
    if not values:
        raise ValueError('no --ks values provided')
    if any(value <= 0 for value in values):
        raise ValueError(f'ks must be positive: {values}')
    return sorted(set(values))


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_tsv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(str(row.get(column, '')) for column in columns) + '\n')


def rank_hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def parse_rank(value: Any) -> int | None:
    if value is None or value == '':
        return None
    return int(value)


def mean_rank(ranks: Sequence[int | None]) -> float:
    finite = [float(rank) for rank in ranks if rank is not None]
    return float(mean(finite)) if finite else 0.0


def load_family_summary(path: Path) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    output: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    with path.open(encoding='utf-8') as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            if row['family'] == '__all__':
                continue
            parsed: dict[str, Any] = dict(row)
            for key, value in list(row.items()):
                if key == 'queries':
                    parsed[key] = int(value)
                elif key.startswith(
                    (
                        'baseline_hit@',
                        'candidate_hit@',
                        'delta_hit@',
                        'baseline_first_positive_rank_mean',
                        'candidate_first_positive_rank_mean',
                    ),
                ):
                    parsed[key] = float(value)
                elif key.startswith(('gain@', 'loss@', 'net@')):
                    parsed[key] = int(value)
            output[(row['surface'], row['budget'], row['ranker'], row['family'])] = parsed
    return output


def use_candidate_for_policy(policy: str, row: dict[str, Any]) -> bool:
    if policy == 'baseline_m6e':
        return False
    if policy == 'always_rrf':
        return True
    if policy == 'family_delta_guard_100':
        return float(row['delta_hit@100']) >= 0.0
    if policy == 'family_delta_guard_50_100':
        return float(row['delta_hit@50']) >= 0.0 and float(row['delta_hit@100']) >= 0.0
    if policy == 'family_delta_guard_20_50_100':
        return (
            float(row['delta_hit@20']) >= 0.0
            and float(row['delta_hit@50']) >= 0.0
            and float(row['delta_hit@100']) >= 0.0
        )
    if policy == 'family_gain_only_100':
        return float(row['delta_hit@100']) > 0.0
    if policy == 'family_no_loss_100':
        return int(row['loss@100']) == 0 and float(row['delta_hit@100']) >= 0.0
    if policy == 'family_no_loss_20_50_100':
        return (
            int(row['loss@20']) == 0
            and int(row['loss@50']) == 0
            and int(row['loss@100']) == 0
            and float(row['delta_hit@100']) >= 0.0
        )
    raise KeyError(f'unknown policy: {policy}')


def new_stats(ks: Sequence[int]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'baseline_rank_values': [],
        'queries': 0,
        'selected_rank_values': [],
        'use_baseline_queries': 0,
        'use_candidate_queries': 0,
    }
    for k in ks:
        payload[f'baseline_hit_count@{k}'] = 0
        payload[f'selected_hit_count@{k}'] = 0
        payload[f'gain@{k}'] = 0
        payload[f'loss@{k}'] = 0
        payload[f'both_hit@{k}'] = 0
        payload[f'both_miss@{k}'] = 0
    return payload


def finalize_stats(
    rows: dict[tuple[str, str, str, str], dict[str, Any]],
    family_decisions: dict[tuple[str, str, str, str], dict[str, int]],
    *,
    ks: Sequence[int],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for (surface, budget, ranker, policy), stats in sorted(rows.items()):
        queries = max(1, int(stats['queries']))
        decisions = family_decisions.get((surface, budget, ranker, policy), {})
        row: dict[str, Any] = {
            'surface': surface,
            'budget': budget,
            'ranker': ranker,
            'policy': policy,
            'queries': int(stats['queries']),
            'use_candidate_queries': int(stats['use_candidate_queries']),
            'use_baseline_queries': int(stats['use_baseline_queries']),
            'use_candidate_families': int(decisions.get('use_candidate_families', 0)),
            'use_baseline_families': int(decisions.get('use_baseline_families', 0)),
            'baseline_first_positive_rank_mean': mean_rank(stats['baseline_rank_values']),
            'selected_first_positive_rank_mean': mean_rank(stats['selected_rank_values']),
        }
        for k in ks:
            base_count = int(stats[f'baseline_hit_count@{k}'])
            selected_count = int(stats[f'selected_hit_count@{k}'])
            row[f'baseline_hit@{k}'] = base_count / queries
            row[f'selected_hit@{k}'] = selected_count / queries
            row[f'delta_hit@{k}'] = (selected_count - base_count) / queries
            row[f'gain@{k}'] = int(stats[f'gain@{k}'])
            row[f'loss@{k}'] = int(stats[f'loss@{k}'])
            row[f'net@{k}'] = int(stats[f'gain@{k}']) - int(stats[f'loss@{k}'])
        output.append(row)
    return output


def main() -> int:
    args = parse_args()
    ks = parse_ks(str(args.ks))
    rankers = list(dict.fromkeys(str(value) for value in args.ranker))
    budgets = list(dict.fromkeys(str(value) for value in args.budget))
    policies = list(dict.fromkeys(str(value) for value in args.policy))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    family_summary = load_family_summary(args.family_summary)
    decision_by_key: dict[tuple[str, str, str, str, str], bool] = {}
    family_decision_rows: list[dict[str, Any]] = []
    family_decision_counts: dict[tuple[str, str, str, str], dict[str, int]] = defaultdict(
        lambda: {
            'use_baseline_families': 0,
            'use_candidate_families': 0,
        },
    )
    for (surface, budget, ranker, family), summary_row in sorted(family_summary.items()):
        if ranker not in rankers or budget not in budgets:
            continue
        for policy in policies:
            use_candidate = use_candidate_for_policy(policy, summary_row)
            decision_by_key[(surface, budget, ranker, family, policy)] = use_candidate
            count_key = (surface, budget, ranker, policy)
            if use_candidate:
                family_decision_counts[count_key]['use_candidate_families'] += 1
            else:
                family_decision_counts[count_key]['use_baseline_families'] += 1
            family_decision_rows.append(
                {
                    'surface': surface,
                    'budget': budget,
                    'ranker': ranker,
                    'policy': policy,
                    'family': family,
                    'queries': summary_row['queries'],
                    'use_candidate': int(use_candidate),
                    'delta_hit@20': summary_row.get('delta_hit@20', ''),
                    'delta_hit@50': summary_row.get('delta_hit@50', ''),
                    'delta_hit@100': summary_row.get('delta_hit@100', ''),
                    'gain@100': summary_row.get('gain@100', ''),
                    'loss@100': summary_row.get('loss@100', ''),
                },
            )

    stats_by_policy: dict[tuple[str, str, str, str], dict[str, Any]] = defaultdict(
        lambda: new_stats(ks),
    )
    for row in iter_jsonl(args.paired_query_outcomes):
        ranker = str(row['ranker'])
        budget = str(row['budget'])
        if ranker not in rankers or budget not in budgets:
            continue
        surface = str(row['surface'])
        family = str(row['family'])
        baseline_rank = parse_rank(row.get('baseline_rank'))
        candidate_rank = parse_rank(row.get('candidate_rank'))
        for policy in policies:
            decision_key = (surface, budget, ranker, family, policy)
            if decision_key not in decision_by_key:
                raise KeyError(f'missing family decision: {decision_key}')
            use_candidate = decision_by_key[decision_key]
            selected_rank = candidate_rank if use_candidate else baseline_rank
            stat_key = (surface, budget, ranker, policy)
            stats = stats_by_policy[stat_key]
            stats['queries'] += 1
            stats['baseline_rank_values'].append(baseline_rank)
            stats['selected_rank_values'].append(selected_rank)
            if use_candidate:
                stats['use_candidate_queries'] += 1
            else:
                stats['use_baseline_queries'] += 1
            for k in ks:
                baseline_hit = rank_hit(baseline_rank, k)
                selected_hit = rank_hit(selected_rank, k)
                stats[f'baseline_hit_count@{k}'] += int(baseline_hit)
                stats[f'selected_hit_count@{k}'] += int(selected_hit)
                stats[f'gain@{k}'] += int(selected_hit and not baseline_hit)
                stats[f'loss@{k}'] += int(baseline_hit and not selected_hit)
                stats[f'both_hit@{k}'] += int(baseline_hit and selected_hit)
                stats[f'both_miss@{k}'] += int(not baseline_hit and not selected_hit)

    surface_rows = finalize_stats(
        stats_by_policy,
        family_decision_counts,
        ks=ks,
    )

    base_columns = [
        'surface',
        'budget',
        'ranker',
        'policy',
        'queries',
        'use_candidate_queries',
        'use_baseline_queries',
        'use_candidate_families',
        'use_baseline_families',
        'baseline_first_positive_rank_mean',
        'selected_first_positive_rank_mean',
    ]
    metric_columns: list[str] = []
    for k in ks:
        metric_columns.extend(
            [
                f'baseline_hit@{k}',
                f'selected_hit@{k}',
                f'delta_hit@{k}',
                f'gain@{k}',
                f'loss@{k}',
                f'net@{k}',
            ],
        )
    surface_columns = base_columns + metric_columns
    write_tsv(args.output_dir / 'policy_surface_summary.tsv', surface_rows, surface_columns)

    family_columns = [
        'surface',
        'budget',
        'ranker',
        'policy',
        'family',
        'queries',
        'use_candidate',
        'delta_hit@20',
        'delta_hit@50',
        'delta_hit@100',
        'gain@100',
        'loss@100',
    ]
    write_tsv(
        args.output_dir / 'policy_family_decisions.tsv',
        family_decision_rows,
        family_columns,
    )

    summary = {
        'budgets': budgets,
        'family_decisions_tsv': str(args.output_dir / 'policy_family_decisions.tsv'),
        'family_summary': str(args.family_summary),
        'ks': ks,
        'paired_query_outcomes': str(args.paired_query_outcomes),
        'policies': policies,
        'rankers': rankers,
        'schema_version': 1,
        'surface_summary': surface_rows,
        'surface_summary_tsv': str(args.output_dir / 'policy_surface_summary.tsv'),
    }
    summary_path = args.output_dir / 'policy_audit_summary.json'
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )

    md_lines = [
        '# QA M7 Stage2 Family Router Policy Audit',
        '',
        'This is a no-training policy simulation over B6 paired outcomes.',
        '',
        '## Surface Summary',
        '',
    ]
    headers = [
        'surface',
        'budget',
        'ranker',
        'policy',
        'candidate families',
        'delta@20',
        'delta@50',
        'delta@100',
        'delta@400',
        'delta@800',
        'loss@100',
    ]
    md_lines.append('| ' + ' | '.join(headers) + ' |')
    md_lines.append('| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for row in surface_rows:
        values = [
            str(row['surface']),
            str(row['budget']),
            str(row['ranker']),
            str(row['policy']),
            str(row['use_candidate_families']),
            f'{float(row.get("delta_hit@20", 0.0)):+.6f}',
            f'{float(row.get("delta_hit@50", 0.0)):+.6f}',
            f'{float(row.get("delta_hit@100", 0.0)):+.6f}',
            f'{float(row.get("delta_hit@400", 0.0)):+.6f}',
            f'{float(row.get("delta_hit@800", 0.0)):+.6f}',
            str(row.get('loss@100', 0)),
        ]
        md_lines.append('| ' + ' | '.join(values) + ' |')
    (args.output_dir / 'policy_audit_summary.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'summary': str(summary_path),
                'surface_rows': len(surface_rows),
                'family_decision_rows': len(family_decision_rows),
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
