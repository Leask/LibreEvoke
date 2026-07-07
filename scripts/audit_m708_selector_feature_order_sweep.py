#!/usr/bin/env python3
"""Sweep heuristic atom orderings for M704 target recovery.

M705 and M707 trained selectors but did not recover enough target atoms. M708
checks whether the existing candidate features contain a simple ordering that
can recover the M704 target set before we spend more effort on model training.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m706_budgeted_selector_failure import add_bucket
from audit_m706_budgeted_selector_failure import oracle_rows
from audit_m706_budgeted_selector_failure import summarize_counter
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m705_budgeted_set_selector import QueryEntry
from train_m705_budgeted_set_selector import collect_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m708_selector_feature_order_sweep_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    score_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M708 selector feature ordering sweep.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='arguana,cqadupstack,fiqa,scidocs')
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=0.0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=0)
    parser.add_argument('--doc-atom-head', type=int, default=48)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=0)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--budgets', default='24,48,96,192,384')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def feature(row: dict[str, Any], name: str) -> float:
    return float((row.get('features') or {}).get(name) or 0.0)


def impact(row: dict[str, Any]) -> float:
    return float(row.get('impact') or 0.0)


def score(row: dict[str, Any], score_name: str) -> float:
    if score_name == 'abs_vote_sum':
        return feature(row, 'abs_vote_sum')
    if score_name == 'same_minus_opposite':
        return feature(row, 'same_sign_vote_sum') - feature(
            row,
            'opposite_sign_vote_sum',
        )
    if score_name == 'same_sign_vote_sum':
        return feature(row, 'same_sign_vote_sum')
    if score_name == 'positive_minus_negative':
        return feature(row, 'positive_vote_share') - feature(
            row,
            'negative_vote_share',
        )
    if score_name == 'score_weight_sum':
        return feature(row, 'score_weight_sum')
    if score_name == 'signed_vote_sum':
        return feature(row, 'signed_vote_sum')
    if score_name == 'candidate_abs_impact':
        return abs(impact(row))
    if score_name == 'candidate_positive_impact':
        return impact(row)
    if score_name == 'source_count':
        return feature(row, 'max_source_count')
    if score_name == 'p1_rank_recip':
        return feature(row, 'max_p1_rank_recip')
    if score_name == 'weighted_same_support':
        return (
            feature(row, 'abs_vote_sum')
            * max(0.0, feature(row, 'positive_vote_share'))
            * (1.0 + max(0.0, feature(row, 'same_sign_vote_sum')))
        )
    if score_name == 'impact_same_support':
        return (
            abs(impact(row))
            * (1.0 + max(0.0, feature(row, 'same_sign_vote_sum')))
            * max(0.0, feature(row, 'positive_vote_share'))
        )
    if score_name == 'risk_penalized_support':
        return (
            feature(row, 'abs_vote_sum')
            + feature(row, 'same_sign_vote_sum')
            - feature(row, 'opposite_sign_vote_sum')
            - 2.0 * feature(row, 'negative_vote_share')
        )
    raise ValueError(f'unknown score: {score_name}')


def score_names() -> tuple[str, ...]:
    return (
        'abs_vote_sum',
        'same_minus_opposite',
        'same_sign_vote_sum',
        'positive_minus_negative',
        'score_weight_sum',
        'signed_vote_sum',
        'candidate_abs_impact',
        'candidate_positive_impact',
        'source_count',
        'p1_rank_recip',
        'weighted_same_support',
        'impact_same_support',
        'risk_penalized_support',
    )


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for score_name in score_names():
        for budget in parse_ints(args.budgets):
            result.append(Variant(
                budget=budget,
                name=f'{score_name}_b{budget}',
                score_name=score_name,
            ))
    return result


def collect_entries(args: argparse.Namespace) -> list[QueryEntry]:
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    entries = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            entries.extend(collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
            ))
    return entries


def rank_rows(entry: QueryEntry, variant: Variant) -> list[dict[str, Any]]:
    rows = [dict(row) for row in entry.candidate_rows]
    rows.sort(key=lambda row: (
        -score(row, variant.score_name),
        int(row['atom_id']),
    ))
    return rows


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    entries = collect_entries(args)
    variant_rows = variants(args)
    counters = {
        'all': Counter(),
        'eval': Counter(),
        'train': Counter(),
    }
    for entry in entries:
        oracle = oracle_rows(entry)
        split_bucket = 'train' if entry.split == 'train' else 'eval'
        for variant in variant_rows:
            ranked = rank_rows(entry, variant)
            selected = ranked[:variant.budget]
            oracle_selected = oracle[:variant.budget]
            for bucket in ('all', split_bucket):
                add_bucket(
                    counters[bucket],
                    budget=variant.budget,
                    entry=entry,
                    learned_rows=selected,
                    oracle_selected=oracle_selected,
                    scored_rows=ranked,
                )
    surfaces = {
        surface: {
            variant.name: summarize_counter(counter, variant.budget)
            for variant in variant_rows
        }
        for surface, counter in counters.items()
    }
    payload = {
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'datasets': sorted(set(entry.dataset for entry in entries)),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'score_names': list(score_names()),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm708_selector_feature_order_sweep_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def best_rows(rows: dict[str, Any], limit: int = 14) -> list[tuple[str, Any]]:
    return sorted(
        rows.items(),
        key=lambda item: (
            -float(item[1]['learned_target_recall']),
            float(item[1]['learned_negative_only_share']),
            -float(item[1]['learned_oracle_overlap_share']),
            item[0],
        ),
    )[:limit]


def interpret(payload: dict[str, Any]) -> str:
    name, row = best_rows(payload['surfaces']['eval'], limit=1)[0]
    gap = row['oracle_target_recall'] - row['learned_target_recall']
    if row['learned_target_recall'] >= 0.85 and gap <= 0.15:
        return (
            f'M708 finds a feature ordering worth native canary: {name} has '
            f"target recall {row['learned_target_recall']:.6f} vs oracle "
            f"{row['oracle_target_recall']:.6f}, gap {gap:.6f}, "
            f"negative-only {row['learned_negative_only_share']:.6f}."
        )
    return (
        f'M708 finds no simple feature ordering that recovers the M704 target '
        f"set. Best {name} has target recall "
        f"{row['learned_target_recall']:.6f} vs oracle "
        f"{row['oracle_target_recall']:.6f}, gap {gap:.6f}, "
        f"negative-only {row['learned_negative_only_share']:.6f}."
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M708 Selector Feature Order Sweep',
        '',
        (
            'M708 tests whether existing candidate features contain a simple '
            'ordering that recovers M704 target atoms. It uses no training and '
            'does not run native reranking.'
        ),
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface.title()} Surface',
            '',
            '| Variant | Budget | Target visibility | Target recall | '
            'Oracle target recall | Negative-only | Oracle overlap |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, row in best_rows(payload['surfaces'][surface], limit=16):
            lines.append(
                f"| `{name}` | {row['budget']} | "
                f"{row['target_visibility_share']:.6f} | "
                f"{row['learned_target_recall']:.6f} | "
                f"{row['oracle_target_recall']:.6f} | "
                f"{row['learned_negative_only_share']:.6f} | "
                f"{row['learned_oracle_overlap_share']:.6f} |"
            )
        lines.append('')
    lines.extend([
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    payload = evaluate(args)
    output_json = args.output_json or args.output_root / 'm708_summary.json'
    output_md = args.output_md or args.output_root / 'm708_report.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
    }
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
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
