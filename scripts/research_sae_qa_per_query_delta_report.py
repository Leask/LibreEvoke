#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare q3 per-query autopsy JSONL files.',
    )
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--baseline-label', default='baseline')
    parser.add_argument('--candidate-label', default='candidate')
    parser.add_argument('--scorer', default='sparse_dot')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k-examples', type=int, default=50)
    return parser.parse_args()


def load_rows(path: Path, scorer: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = str(row['query_id'])
            scorers = row.get('scorers') or {}
            if scorer not in scorers:
                raise KeyError(f'{path}:{line_no} missing scorer {scorer!r}')
            score_row = dict(scorers[scorer])
            score_row['query_id'] = query_id
            score_row['relevant_count'] = int(row.get('relevant_count') or 0)
            score_row['positive_overlap_max'] = float(
                row.get('positive_overlap_max') or 0.0,
            )
            score_row['query_active_atom_count'] = int(
                row.get('query_active_atom_count') or 0,
            )
            rows[query_id] = score_row
    return rows


def family_key(query_id: str) -> str:
    if ':q:' in query_id:
        return query_id.split(':q:', 1)[0]
    parts = query_id.split(':')
    if len(parts) >= 3:
        return ':'.join(parts[:-1])
    return query_id


def rank_value(row: dict[str, Any]) -> int | None:
    value = row.get('first_positive_rank')
    if value is None:
        return None
    return int(value)


def bool_value(row: dict[str, Any], key: str) -> bool:
    return bool(row.get(key))


def numeric(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if value is None:
        return 0.0
    return float(value)


def rank_delta(base: dict[str, Any], cand: dict[str, Any]) -> float | None:
    base_rank = rank_value(base)
    cand_rank = rank_value(cand)
    if base_rank is None and cand_rank is None:
        return None
    if base_rank is None:
        return 10_000.0 - float(cand_rank or 0)
    if cand_rank is None:
        return -10_000.0 + float(base_rank)
    return float(base_rank - cand_rank)


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {'mean': 0.0, 'min': 0.0, 'max': 0.0}
    return {
        'mean': float(mean(values)),
        'min': float(min(values)),
        'max': float(max(values)),
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = load_rows(args.baseline, args.scorer)
    candidate = load_rows(args.candidate, args.scorer)
    common_ids = sorted(set(baseline) & set(candidate))
    if not common_ids:
        raise SystemExit('no overlapping query ids')

    delta_rows: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query_id in common_ids:
        base = baseline[query_id]
        cand = candidate[query_id]
        rd = rank_delta(base, cand)
        top20_delta = int(bool_value(cand, 'first_positive_top20')) - int(
            bool_value(base, 'first_positive_top20'),
        )
        top100_delta = int(bool_value(cand, 'first_positive_top100')) - int(
            bool_value(base, 'first_positive_top100'),
        )
        inclusion_delta = int(
            bool_value(cand, 'positive_candidate_inclusion'),
        ) - int(bool_value(base, 'positive_candidate_inclusion'))
        row = {
            'query_id': query_id,
            'family': family_key(query_id),
            'baseline_rank': rank_value(base),
            'candidate_rank': rank_value(cand),
            'rank_delta_positive_is_better': rd,
            'top20_delta': top20_delta,
            'top100_delta': top100_delta,
            'inclusion_delta': inclusion_delta,
            'baseline_postings_touched': numeric(base, 'postings_touched'),
            'candidate_postings_touched': numeric(cand, 'postings_touched'),
            'postings_touched_delta': numeric(cand, 'postings_touched')
            - numeric(base, 'postings_touched'),
            'baseline_candidate_docs_opened': numeric(
                base,
                'candidate_docs_opened_proxy',
            ),
            'candidate_candidate_docs_opened': numeric(
                cand,
                'candidate_docs_opened_proxy',
            ),
            'candidate_docs_opened_delta': numeric(
                cand,
                'candidate_docs_opened_proxy',
            )
            - numeric(base, 'candidate_docs_opened_proxy'),
            'baseline_positive_overlap_max': numeric(base, 'positive_overlap_max'),
            'candidate_positive_overlap_max': numeric(cand, 'positive_overlap_max'),
            'positive_overlap_max_delta': numeric(cand, 'positive_overlap_max')
            - numeric(base, 'positive_overlap_max'),
            'relevant_count': int(cand.get('relevant_count') or 0),
        }
        delta_rows.append(row)
        groups[row['family']].append(row)

    def rank_sort_value(row: dict[str, Any]) -> float:
        value = row['rank_delta_positive_is_better']
        return float(value if value is not None else 0.0)

    family_rows: list[dict[str, Any]] = []
    for family, rows in sorted(groups.items()):
        rank_deltas = [
            float(row['rank_delta_positive_is_better'])
            for row in rows
            if row['rank_delta_positive_is_better'] is not None
        ]
        family_rows.append(
            {
                'family': family,
                'queries': len(rows),
                'rank_delta': summarize(rank_deltas),
                'top20_gain': sum(1 for row in rows if row['top20_delta'] > 0),
                'top20_loss': sum(1 for row in rows if row['top20_delta'] < 0),
                'top100_gain': sum(1 for row in rows if row['top100_delta'] > 0),
                'top100_loss': sum(1 for row in rows if row['top100_delta'] < 0),
                'inclusion_gain': sum(
                    1 for row in rows if row['inclusion_delta'] > 0
                ),
                'inclusion_loss': sum(
                    1 for row in rows if row['inclusion_delta'] < 0
                ),
                'postings_touched_delta_mean': float(
                    mean(row['postings_touched_delta'] for row in rows),
                ),
                'candidate_docs_opened_delta_mean': float(
                    mean(row['candidate_docs_opened_delta'] for row in rows),
                ),
                'positive_overlap_max_delta_mean': float(
                    mean(row['positive_overlap_max_delta'] for row in rows),
                ),
            },
        )

    wins = sorted(delta_rows, key=rank_sort_value, reverse=True)[
        : args.top_k_examples
    ]
    losses = sorted(delta_rows, key=rank_sort_value)[: args.top_k_examples]
    summary = {
        'baseline': str(args.baseline),
        'baseline_label': args.baseline_label,
        'candidate': str(args.candidate),
        'candidate_label': args.candidate_label,
        'common_queries': len(common_ids),
        'missing_in_baseline': len(set(candidate) - set(baseline)),
        'missing_in_candidate': len(set(baseline) - set(candidate)),
        'scorer': args.scorer,
        'overall': {
            'rank_delta': summarize(
                [
                    float(row['rank_delta_positive_is_better'])
                    for row in delta_rows
                    if row['rank_delta_positive_is_better'] is not None
                ],
            ),
            'top20_gain': sum(1 for row in delta_rows if row['top20_delta'] > 0),
            'top20_loss': sum(1 for row in delta_rows if row['top20_delta'] < 0),
            'top100_gain': sum(1 for row in delta_rows if row['top100_delta'] > 0),
            'top100_loss': sum(1 for row in delta_rows if row['top100_delta'] < 0),
            'inclusion_gain': sum(
                1 for row in delta_rows if row['inclusion_delta'] > 0
            ),
            'inclusion_loss': sum(
                1 for row in delta_rows if row['inclusion_delta'] < 0
            ),
            'postings_touched_delta_mean': float(
                mean(row['postings_touched_delta'] for row in delta_rows),
            ),
            'candidate_docs_opened_delta_mean': float(
                mean(row['candidate_docs_opened_delta'] for row in delta_rows),
            ),
            'positive_overlap_max_delta_mean': float(
                mean(row['positive_overlap_max_delta'] for row in delta_rows),
            ),
        },
        'families': family_rows,
        'top_wins': wins,
        'top_losses': losses,
    }
    (args.output_dir / 'per_query_delta_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding='utf-8',
    )

    columns = [
        'query_id',
        'family',
        'baseline_rank',
        'candidate_rank',
        'rank_delta_positive_is_better',
        'top20_delta',
        'top100_delta',
        'inclusion_delta',
        'postings_touched_delta',
        'candidate_docs_opened_delta',
        'positive_overlap_max_delta',
        'relevant_count',
    ]
    with (args.output_dir / 'per_query_delta.tsv').open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in delta_rows:
            handle.write('\t'.join(str(row[column]) for column in columns) + '\n')

    family_columns = [
        'family',
        'queries',
        'rank_delta_mean',
        'top20_gain',
        'top20_loss',
        'top100_gain',
        'top100_loss',
        'inclusion_gain',
        'inclusion_loss',
        'postings_touched_delta_mean',
        'candidate_docs_opened_delta_mean',
        'positive_overlap_max_delta_mean',
    ]
    with (args.output_dir / 'family_delta.tsv').open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(family_columns) + '\n')
        for row in family_rows:
            handle.write(
                '\t'.join(
                    str(
                        row['rank_delta']['mean']
                        if column == 'rank_delta_mean'
                        else row[column]
                    )
                    for column in family_columns
                )
                + '\n',
            )
    print(json.dumps(summary['overall'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
