#!/usr/bin/env python3
"""Query-level oracle over fixed query-delta movement targets.

M1308 kept signed_sum_s1 as the strongest full shared15 movement signal, but
it stayed row-fragile.  M1309 asks a capacity question before training:

Can the existing signed_sum / mean_teacher movement target family be combined
per query into a row-safe policy if an oracle chooses the movement target?

If this upper bound is weak, training a constrained objective over this target
family is unlikely to be worth a larger run.
"""

from __future__ import annotations

import argparse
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

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1252_signed_sum_policy_stability import dataset_summary
from audit_m1252_signed_sum_policy_stability import evaluate_policy_rows
from audit_m1252_signed_sum_policy_stability import summarize_rows
from audit_m1252_signed_sum_policy_stability import worst_rows
from replay_m1225_cub_specific_atom_native import mean_cub_delta
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1309_query_delta_oracle_upper_bound_v1')
EPSILON = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit query-level oracle over query-delta targets.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--modes', default='signed_sum,mean_teacher')
    parser.add_argument('--scales', default='0.5,0.75,1.0')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def variant_name(mode: str, scale: float) -> str:
    return f'{mode}_s{scale:g}'


def zero_delta() -> dict[str, float]:
    return {key: 0.0 for key in METRIC_KEYS}


def baseline_row(example: dict[str, Any]) -> dict[str, Any]:
    return {
        'baseline_metrics': example['baseline_metrics'],
        'dataset': example['dataset'],
        'delta': zero_delta(),
        'metrics': example['baseline_metrics'],
        'negative_metric_count': 0,
        'query_id': f'{example["dataset"]}:{example["query_id"]}',
        'selected_count': 0,
        'variant': 'baseline',
    }


def utility(delta: dict[str, float]) -> float:
    return sum(float(delta[key]) for key in METRIC_KEYS)


def all_safe(delta: dict[str, float]) -> bool:
    return all(float(delta[key]) >= -EPSILON for key in METRIC_KEYS)


def rank_safe(delta: dict[str, float]) -> bool:
    rank_keys = ('recall_at_100', 'map_at_100', 'ndcg_at_10', 'mrr_at_20')
    return all(float(delta[key]) >= -EPSILON for key in rank_keys)


def choose_oracle(
    rows: list[dict[str, Any]],
    *,
    kind: str,
) -> dict[str, Any]:
    baseline = next(row for row in rows if row['variant'] == 'baseline')
    if kind == 'max_utility':
        candidates = rows
    elif kind == 'all_safe':
        candidates = [
            row for row in rows
            if all_safe(row['delta']) and utility(row['delta']) > EPSILON
        ]
    elif kind == 'rank_safe':
        candidates = [
            row for row in rows
            if rank_safe(row['delta']) and utility(row['delta']) > EPSILON
        ]
    else:
        raise ValueError(f'unknown oracle kind: {kind}')
    if not candidates:
        return dict(baseline, variant=f'oracle_{kind}:baseline')
    chosen = max(
        candidates,
        key=lambda row: (
            utility(row['delta']),
            -float(row['negative_metric_count']),
            float(row['selected_count']),
        ),
    )
    return dict(chosen, variant=f'oracle_{kind}:{chosen["variant"]}')


def rows_by_query(
    *,
    baseline_examples: list[dict[str, Any]],
    variant_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for example in baseline_examples:
        row = baseline_row(example)
        out[row['query_id']] = [row]
    for name, rows in variant_rows.items():
        for row in rows:
            query_id = str(row['query_id'])
            out.setdefault(query_id, []).append(dict(row, variant=name))
    return out


def evaluate_oracles(
    *,
    baseline_examples: list[dict[str, Any]],
    variant_rows: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    query_rows = rows_by_query(
        baseline_examples=baseline_examples,
        variant_rows=variant_rows,
    )
    oracle_rows = {
        'oracle_max_utility': [],
        'oracle_all_safe': [],
        'oracle_rank_safe': [],
    }
    choices: dict[str, Counter[str]] = {
        name: Counter() for name in oracle_rows
    }
    for rows in query_rows.values():
        for name in oracle_rows:
            kind = name.removeprefix('oracle_')
            chosen = choose_oracle(rows, kind=kind)
            chosen_variant = chosen['variant'].split(':', 1)[1]
            choices[name][chosen_variant] += 1
            oracle_rows[name].append(chosen)
    return oracle_rows, {
        name: dict(counter)
        for name, counter in choices.items()
    }


def query_negative_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        key: sum(1 for row in rows if float(row['delta'][key]) < 0.0)
        for key in METRIC_KEYS
    }


def source_summary(
    *,
    baseline: dict[str, Any],
    name: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = summarize_rows(rows)
    row = source_row(baseline=baseline, name=name, summary=summary)
    row['query_negative_counts'] = query_negative_counts(rows)
    row['worst_rows'] = worst_rows(rows)
    return row


def interpret(payload: dict[str, Any]) -> str:
    sources = payload['surface']['sources']
    all_safe_row = sources['oracle_all_safe']
    rank_safe_row = sources['oracle_rank_safe']
    max_row = sources['oracle_max_utility']
    if all_safe_row['negative_metric_count'] == 0 and all_safe_row['score'] > 0:
        return (
            'The existing movement target family has row-safe oracle capacity. '
            'Proceed to train a constrained objective, but do not deploy the '
            'oracle policy.'
        )
    if rank_safe_row['negative_metric_count'] == 0 and rank_safe_row['score'] > 0:
        return (
            'Rank-safe oracle capacity exists, but full metric safety does not. '
            'A constrained objective must include explicit CUB protection.'
        )
    if max_row['score'] > 0:
        return (
            'Only unconstrained utility oracle is positive.  The target family '
            'has movement but not safe capacity; change the source or safety '
            'objective before training.'
        )
    return (
        'The target family lacks useful oracle capacity.  Do not train a '
        'larger objective from this source.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    )
    lines = [
        '# M1309 Query-Delta Oracle Upper Bound',
        '',
        'M1309 tests whether the M1308 movement targets have query-level',
        'oracle capacity before a constrained objective is trained.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        if name == 'baseline':
            continue
        lines.append(
            f"| `{name}` | {row['summary']['mean_selected_count']:.3f} | "
            f"{row['negative_metric_count']} | "
            f"{fmt_delta(row['delta_vs_baseline'])} | "
            f"{row['score']:.6f} |"
        )
    lines.extend([
        '',
        '## Choice Counts',
        '',
    ])
    for name, counts in payload['choice_counts'].items():
        lines.extend([
            f'### `{name}`',
            '',
            '| Source | Queries |',
            '| --- | ---: |',
        ])
        for source, count in sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0]),
        ):
            lines.append(f'| `{source}` | {count} |')
        lines.append('')
    lines.extend([
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    modes = parse_csv(args.modes)
    scales = parse_floats(args.scales)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        variant_rows: dict[str, list[dict[str, Any]]] = {
            variant_name(mode, scale): []
            for mode in modes
            for scale in scales
        }
        for heldout in datasets:
            train_sets = [
                row for row in dataset_rows
                if row['dataset'] != heldout
            ]
            train_atoms = [
                row
                for dataset_row in train_sets
                for row in dataset_row['atom_rows']
            ]
            train_examples = [
                row
                for dataset_row in train_sets
                for row in dataset_row['examples']
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            fold_allowed = allowed_atoms(contrast)
            mean_delta = mean_cub_delta(train_examples, fold_allowed, top_n=8)
            for mode in modes:
                predictions = predictions_for_mode(
                    test_examples,
                    fold_allowed,
                    mean_delta=mean_delta,
                    mode=mode,
                )
                for scale in scales:
                    name = variant_name(mode, scale)
                    rows = evaluate_policy_rows(
                        conn,
                        examples=test_examples,
                        predictions=predictions,
                        scale=scale,
                    )
                    variant_rows[name].extend(rows)
        oracle_rows, choice_counts = evaluate_oracles(
            baseline_examples=all_examples,
            variant_rows=variant_rows,
        )

    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for name, rows in variant_rows.items():
        sources[name] = source_summary(
            baseline=baseline,
            name=name,
            rows=rows,
        )
    for name, rows in oracle_rows.items():
        sources[name] = source_summary(
            baseline=baseline,
            name=name,
            rows=rows,
        )

    output_json = args.output_json or args.output_root / 'm1309_oracle.json'
    output_md = args.output_md or args.output_root / 'm1309_oracle.md'
    payload = {
        'choice_counts': choice_counts,
        'config': {
            'datasets': datasets,
            'limit_queries': args.limit_queries,
            'modes': modes,
            'scales': list(scales),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1309_query_delta_oracle_upper_bound_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
    }
    payload['interpretation'] = interpret(payload)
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
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
