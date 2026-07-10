#!/usr/bin/env python3
"""M1250 native replay for low-action reserve source.

M1248 found that all-actions top8 misses are mostly low-action, single-action
tail atoms.  M1249 showed that top8 + low-action reserve improves the
target/harm frontier.  M1250 tests whether that structural source transfers to
native retrieval metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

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
from audit_m1244_action_source_router_upper_bound import score_action_rows
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1250_low_action_reserve_native_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay low-action reserve source natively.',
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
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def action_delta_rows(
    example: dict[str, Any],
    allowed: set[int],
) -> dict[str, dict[int, tuple[float, float]]]:
    out: dict[str, dict[int, tuple[float, float]]] = {}
    for action in ('high', 'mid', 'low'):
        action_rows = {}
        for row in example['query_delta_rows'].get(action, []):
            atom_id = int(row['atom_id'])
            if atom_id not in allowed or row.get('kind') != 'added':
                continue
            delta = float(row.get('delta', 0.0))
            score = abs(delta)
            action_rows[atom_id] = (score, delta)
        out[action] = action_rows
    return out


def all_ranked_predictions(
    example: dict[str, Any],
    allowed: set[int],
) -> list[tuple[int, float, float]]:
    action_rows = action_delta_rows(example, allowed)
    atoms = sorted({
        atom_id
        for rows in action_rows.values()
        for atom_id in rows
    })
    values = []
    for atom_id in atoms:
        score = 0.0
        delta = 0.0
        for rows in action_rows.values():
            action_value = rows.get(atom_id)
            if action_value is None:
                continue
            action_score, action_delta = action_value
            score += action_score
            delta += action_delta
        values.append((atom_id, score, delta))
    values.sort(key=lambda item: (-item[1], item[0]))
    return values


def low_tail_predictions(
    example: dict[str, Any],
    allowed: set[int],
    *,
    exclude: set[int],
    top_n: int,
) -> list[tuple[int, float, float]]:
    rows_by_atom = action_delta_rows(example, allowed)['low']
    ranked = []
    for score, atom_id in score_action_rows(example, allowed, action='low'):
        if atom_id in exclude:
            continue
        delta = rows_by_atom.get(atom_id, (score, 0.0))[1]
        ranked.append((atom_id, score, delta))
        if len(ranked) >= top_n:
            break
    return ranked


def predictions_by_query(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    low_reserve: int,
) -> dict[str, list[tuple[int, float, float]]]:
    out = {}
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        base = all_ranked_predictions(example, allowed)[:8]
        tail = low_tail_predictions(
            example,
            allowed,
            exclude={atom_id for atom_id, _score, _delta in base},
            top_n=low_reserve,
        )
        out[key] = [*base, *tail]
    return out


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': (
            sum(float(row['selected_count']) for row in rows) / len(rows)
        ),
        'query_count': len(rows),
    }


def evaluate_predictions(
    conn: psycopg.Connection[Any],
    *,
    examples: list[dict[str, Any]],
    predictions: dict[str, list[tuple[int, float, float]]],
    scale: float,
) -> dict[str, Any]:
    rows = []
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        selected = predictions.get(key, [])
        if not selected:
            metrics = example['baseline_metrics']
        else:
            query = generated_query(
                example['context']['query'],
                selected,
                scale=scale,
            )
            feature_rows = query_native_hybrid_feature_rows(
                conn,
                args=example['context']['eval_args'],
                doc_ord_map_table=example['doc_ord_map_table'],
                query=query,
            )
            docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
            metrics = metrics_for_query(
                docs,
                example['context']['qrels'],
                candidate_k=1000,
            )
        rows.append({
            'dataset': example['dataset'],
            'metrics': metrics,
            'query_id': key,
            'selected_count': len(selected),
        })
    return {
        'rows': rows,
        'summary': summarize_rows(rows),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1250 Low-Action Reserve Native Replay',
        '',
        'M1250 tests native transfer for the M1249 low-action reserve source.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        selected = row['summary'].get('mean_selected_count', 0.0)
        lines.append(
            f'| `{row["variant"]}` | {selected:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    best = max(
        [
            row for name, row in payload['surface']['sources'].items()
            if name != 'baseline'
        ],
        key=lambda row: row['score'],
        default=None,
    )
    if best and best['score'] > 0.0 and best['negative_metric_count'] == 0:
        if '_low0_' in str(best['variant']):
            return (
                'The safe native winner is all-actions top8 with query-time '
                'signed deltas, not the low-action reserve.  Expand this '
                'query-delta impact-transfer shape.'
            )
        return (
            'Low-action reserve transfers safely to native metrics on this '
            'surface.  Expand the best reserve shape.'
        )
    return (
        'Low-action reserve does not transfer safely to native metrics on this '
        'surface.  Keep it as target/harm evidence only.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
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
        variant_rows: dict[str, list[dict[str, Any]]] = {}
        folds = []
        for heldout in datasets:
            train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
            train_atoms = [
                row
                for dataset_row in train_rows
                for row in dataset_row['atom_rows']
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            allowed = allowed_atoms(contrast)
            fold = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            }
            for reserve in (0, 2, 4, 8):
                selected = predictions_by_query(
                    test_examples,
                    allowed,
                    low_reserve=reserve,
                )
                for scale in (0.5, 1.0):
                    name = f'm1250_top8_low{reserve}_s{scale:g}'
                    result = evaluate_predictions(
                        conn,
                        examples=test_examples,
                        predictions=selected,
                        scale=scale,
                    )
                    variant_rows.setdefault(name, []).extend(result['rows'])
                    fold[name] = result['summary']
            folds.append(fold)
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for name, rows in variant_rows.items():
        summary = summarize_rows(rows)
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summary,
        )
    output_json = args.output_json or (
        args.output_root / 'm1250_low_action_reserve_native.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1250_low_action_reserve_native.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1250_low_action_reserve_native_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
