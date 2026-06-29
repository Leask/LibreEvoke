#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterable, Sequence


DEFAULT_KS = (20, 50, 100)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'No-training query-feature policy simulation for QA M7 Stage2. '
            'Consumes B7b query_feature_rows.jsonl.'
        ),
    )
    parser.add_argument('--query-feature-rows', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ks', default=','.join(str(k) for k in DEFAULT_KS))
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


def parse_rank(value: Any) -> int | None:
    if value is None or value == '':
        return None
    return int(value)


def rank_hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def mean_rank(ranks: Sequence[int | None]) -> float:
    finite = [float(rank) for rank in ranks if rank is not None]
    return float(mean(finite)) if finite else 0.0


Policy = tuple[str, str, Callable[[dict[str, Any]], bool]]


def policies() -> list[Policy]:
    return [
        (
            'baseline_m6e',
            'Always use M6E baseline.',
            lambda row: False,
        ),
        (
            'always_rrf',
            'Always use B800/B400/B200 RRF rank.',
            lambda row: True,
        ),
        (
            'b7a_family_guard_upper_bound',
            'Use the B7a family_delta_guard_20_50_100 decision. Target only.',
            lambda row: bool(int(row['policy_use_candidate'])),
        ),
        (
            'top20_anchor_ge15',
            'Use RRF when at least 15 RRF top20 docs are also in M6E top100.',
            lambda row: int(row['rrf_top20_anchor_top100_count']) >= 15,
        ),
        (
            'top20_anchor_ge20',
            'Use RRF when all RRF top20 docs are in M6E top100.',
            lambda row: int(row['rrf_top20_anchor_top100_count']) >= 20,
        ),
        (
            'top100_anchor_le80',
            'Fallback when RRF top100 is mostly M6E top100.',
            lambda row: int(row['rrf_top100_anchor_top100_count']) <= 80,
        ),
        (
            'top100_unique_ge21',
            'Use RRF when RRF top100 has at least 21 docs outside M6E top100.',
            lambda row: int(row['rrf_top100_unique_expansion_count']) >= 21,
        ),
        (
            'top100_unique_21_to_60',
            'Use RRF for moderate expansion, fallback for very low/high expansion.',
            lambda row: 21 <= int(row['rrf_top100_unique_expansion_count']) <= 60,
        ),
        (
            'overlap_min_not_41_60',
            'Fallback when min pairwise top100 overlap is 41-60.',
            lambda row: not (41 <= int(row['rank_overlap_min_pair_top100']) <= 60),
        ),
        (
            'risk_combo_v1',
            'Fallback on low top20 anchor support or very high top100 anchor retention.',
            lambda row: (
                int(row['rrf_top20_anchor_top100_count']) >= 15
                and int(row['rrf_top100_anchor_top100_count']) <= 80
            ),
        ),
        (
            'quality_probe_v1',
            'Use RRF when top100 expansion is 21-60 and top20 anchor support is strong.',
            lambda row: (
                21 <= int(row['rrf_top100_unique_expansion_count']) <= 60
                and int(row['rrf_top20_anchor_top100_count']) >= 15
            ),
        ),
    ]


def new_stats(ks: Sequence[int]) -> dict[str, Any]:
    stats: dict[str, Any] = {
        'baseline_rank_values': [],
        'queries': 0,
        'selected_rank_values': [],
        'use_baseline_queries': 0,
        'use_rrf_queries': 0,
    }
    for k in ks:
        stats[f'baseline_hit_count@{k}'] = 0
        stats[f'selected_hit_count@{k}'] = 0
        stats[f'gain@{k}'] = 0
        stats[f'loss@{k}'] = 0
    return stats


def main() -> int:
    args = parse_args()
    ks = parse_ks(str(args.ks))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    policy_specs = policies()
    stats_by_policy: dict[tuple[str, str, str], dict[str, Any]] = {}
    descriptions = {name: description for name, description, _fn in policy_specs}

    for row in iter_jsonl(args.query_feature_rows):
        surface = str(row['surface'])
        budget = str(row['budget'])
        baseline_rank = parse_rank(row.get('baseline_rank'))
        rrf_rank = parse_rank(row.get('rrf_rank'))
        for policy_name, _description, choose_rrf in policy_specs:
            key = (surface, budget, policy_name)
            stats = stats_by_policy.setdefault(key, new_stats(ks))
            use_rrf = choose_rrf(row)
            selected_rank = rrf_rank if use_rrf else baseline_rank
            stats['queries'] += 1
            stats['baseline_rank_values'].append(baseline_rank)
            stats['selected_rank_values'].append(selected_rank)
            if use_rrf:
                stats['use_rrf_queries'] += 1
            else:
                stats['use_baseline_queries'] += 1
            for k in ks:
                baseline_hit = rank_hit(baseline_rank, k)
                selected_hit = rank_hit(selected_rank, k)
                stats[f'baseline_hit_count@{k}'] += int(baseline_hit)
                stats[f'selected_hit_count@{k}'] += int(selected_hit)
                stats[f'gain@{k}'] += int(selected_hit and not baseline_hit)
                stats[f'loss@{k}'] += int(baseline_hit and not selected_hit)

    rows: list[dict[str, Any]] = []
    for (surface, budget, policy_name), stats in sorted(stats_by_policy.items()):
        queries = max(1, int(stats['queries']))
        row: dict[str, Any] = {
            'surface': surface,
            'budget': budget,
            'policy': policy_name,
            'description': descriptions[policy_name],
            'queries': int(stats['queries']),
            'use_rrf_queries': int(stats['use_rrf_queries']),
            'use_rrf_rate': int(stats['use_rrf_queries']) / queries,
            'use_baseline_queries': int(stats['use_baseline_queries']),
            'baseline_first_positive_rank_mean': mean_rank(stats['baseline_rank_values']),
            'selected_first_positive_rank_mean': mean_rank(stats['selected_rank_values']),
        }
        for k in ks:
            baseline_count = int(stats[f'baseline_hit_count@{k}'])
            selected_count = int(stats[f'selected_hit_count@{k}'])
            row[f'baseline_hit@{k}'] = baseline_count / queries
            row[f'selected_hit@{k}'] = selected_count / queries
            row[f'delta_hit@{k}'] = (selected_count - baseline_count) / queries
            row[f'gain@{k}'] = int(stats[f'gain@{k}'])
            row[f'loss@{k}'] = int(stats[f'loss@{k}'])
            row[f'net@{k}'] = int(stats[f'gain@{k}']) - int(stats[f'loss@{k}'])
        rows.append(row)

    columns = [
        'surface',
        'budget',
        'policy',
        'description',
        'queries',
        'use_rrf_queries',
        'use_rrf_rate',
        'use_baseline_queries',
        'baseline_first_positive_rank_mean',
        'selected_first_positive_rank_mean',
    ]
    for k in ks:
        columns.extend(
            [
                f'baseline_hit@{k}',
                f'selected_hit@{k}',
                f'delta_hit@{k}',
                f'gain@{k}',
                f'loss@{k}',
                f'net@{k}',
            ],
        )
    write_tsv(args.output_dir / 'feature_policy_summary.tsv', rows, columns)

    summary = {
        'ks': ks,
        'policies': [
            {'name': name, 'description': description}
            for name, description, _fn in policy_specs
        ],
        'query_feature_rows': str(args.query_feature_rows),
        'schema_version': 1,
        'surface_summary': rows,
        'surface_summary_tsv': str(args.output_dir / 'feature_policy_summary.tsv'),
    }
    summary_path = args.output_dir / 'feature_policy_sim_summary.json'
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )

    md_lines = [
        '# QA M7 Stage2 Feature Policy Simulation',
        '',
        'No-training simulation over B7b query features.',
        '',
        '| surface | budget | policy | use RRF | delta@20 | delta@50 | delta@100 | loss@100 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    preferred_order = [
        'baseline_m6e',
        'always_rrf',
        'b7a_family_guard_upper_bound',
        'top20_anchor_ge15',
        'top100_anchor_le80',
        'top100_unique_21_to_60',
        'risk_combo_v1',
        'quality_probe_v1',
    ]
    order = {name: index for index, name in enumerate(preferred_order)}
    display_rows = sorted(
        rows,
        key=lambda row: (
            str(row['surface']),
            str(row['budget']),
            order.get(str(row['policy']), 100),
            str(row['policy']),
        ),
    )
    for row in display_rows:
        if row['budget'] != 'B800' and row['policy'] not in ('always_rrf', 'baseline_m6e'):
            continue
        md_lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    str(row['budget']),
                    str(row['policy']),
                    f'{float(row["use_rrf_rate"]):.6f}',
                    f'{float(row["delta_hit@20"]):+.6f}',
                    f'{float(row["delta_hit@50"]):+.6f}',
                    f'{float(row["delta_hit@100"]):+.6f}',
                    str(row['loss@100']),
                ],
            )
            + ' |',
        )
    (args.output_dir / 'feature_policy_sim_summary.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'summary': str(summary_path),
                'rows': len(rows),
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
