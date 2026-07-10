#!/usr/bin/env python3
"""Audit native outcomes for action-aware atom sources.

M1290 showed that generic raw atom candidates do not expose enough safe
effective atoms for a deployable selector.  M1291 changes the source, not the
classifier: action-aware and CUB-aware atoms are labelled by single-atom native
metric movement before any model training.
"""

from __future__ import annotations

import argparse
import json
import math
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
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1225_cub_specific_atom_native import mean_cub_delta
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1291_action_source_atom_outcome_v1')
EPSILON = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit action-source single-atom native outcomes.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default='arguana,cqadupstack,fiqa,scidocs')
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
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
    parser.add_argument('--sources',
                        default='signed_sum,high,mid,low,cub_source_abs')
    parser.add_argument('--source-top-n', type=int, default=8)
    parser.add_argument('--scales', default='1.0')
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=20)
    return parser.parse_args()


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def query_key(example: dict[str, Any]) -> str:
    return f'{example["dataset"]}:{example["query_id"]}'


def action_rows_by_atom(
    example: dict[str, Any],
    allowed: set[int],
) -> dict[str, dict[int, tuple[float, float]]]:
    out: dict[str, dict[int, tuple[float, float]]] = {}
    for action in ACTION_NAMES:
        rows = {}
        for row in example['query_delta_rows'].get(action, []):
            atom_id = int(row['atom_id'])
            if atom_id not in allowed or row.get('kind') != 'added':
                continue
            delta = float(row.get('delta', 0.0))
            rows[atom_id] = (abs(delta), delta)
        out[action] = rows
    return out


def action_source_candidates(
    example: dict[str, Any],
    allowed: set[int],
    *,
    source: str,
    top_n: int,
) -> list[tuple[int, float, float]]:
    rows_by_action = action_rows_by_atom(example, allowed)
    ranked = []
    if source in ACTION_NAMES:
        for atom_id, (score, delta) in rows_by_action[source].items():
            ranked.append((atom_id, score, delta))
    elif source == 'signed_sum':
        atom_ids = sorted({
            atom_id
            for rows in rows_by_action.values()
            for atom_id in rows
        })
        for atom_id in atom_ids:
            score = 0.0
            delta = 0.0
            for rows in rows_by_action.values():
                if atom_id not in rows:
                    continue
                action_score, action_delta = rows[atom_id]
                score += action_score
                delta += action_delta
            ranked.append((atom_id, score, delta))
    else:
        raise ValueError(f'unsupported action source: {source}')
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:top_n]


def cub_source_candidates(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
    mean_delta: dict[int, float],
    *,
    top_n: int,
) -> dict[str, list[tuple[int, float, float]]]:
    rows = candidate_rows(examples, allowed, contrast)
    by_query: dict[str, list[tuple[float, int]]] = {}
    for row in rows:
        atom_id = int(row['atom_id'])
        if atom_id not in mean_delta:
            continue
        key = f'{row["dataset"]}:{row["query_id"]}'
        by_query.setdefault(key, []).append((score_rule(row, 'source_abs'),
                                             atom_id))
    out = {}
    for key, values in by_query.items():
        ranked = sorted(values, key=lambda item: (-item[0], item[1]))[:top_n]
        out[key] = [
            (atom_id, score, mean_delta[atom_id])
            for score, atom_id in ranked
        ]
    return out


def is_effective(delta: dict[str, float]) -> bool:
    if any(float(delta[key]) < -EPSILON for key in METRIC_KEYS):
        return False
    return any(
        float(delta[key]) > EPSILON
        for key in ('recall_at_100', 'map_at_100', 'ndcg_at_10', 'mrr_at_20')
    )


def is_harmful(delta: dict[str, float]) -> bool:
    return any(float(delta[key]) < -EPSILON for key in METRIC_KEYS)


def evaluate_single_atom(
    conn: psycopg.Connection[Any],
    *,
    example: dict[str, Any],
    prediction: tuple[int, float, float],
    scale: float,
) -> dict[str, Any]:
    query = generated_query(
        example['context']['query'],
        [prediction],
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
    delta = metric_delta(example['baseline_metrics'], metrics)
    return {
        'delta': delta,
        'effective': int(is_effective(delta)),
        'harmful': int(is_harmful(delta)),
        'metrics': metrics,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    surfaces = {'all': rows}
    for source in sorted({row['source'] for row in rows}):
        surfaces[f'source:{source}'] = [
            row for row in rows
            if row['source'] == source
        ]
    for dataset in sorted({row['dataset'] for row in rows}):
        surfaces[f'dataset:{dataset}'] = [
            row for row in rows
            if row['dataset'] == dataset
        ]
    for name, surface_rows in surfaces.items():
        if not surface_rows:
            continue
        metric_means = {
            key: sum(float(row['delta'][key]) for row in surface_rows)
            / len(surface_rows)
            for key in METRIC_KEYS
        }
        summary[name] = {
            **metric_means,
            'effective_share': sum(row['effective'] for row in surface_rows)
            / len(surface_rows),
            'harmful_share': sum(row['harmful'] for row in surface_rows)
            / len(surface_rows),
            'rows': len(surface_rows),
        }
    return summary


def score_summary(row: dict[str, Any]) -> float:
    return (
        float(row['recall_at_100'])
        + float(row['map_at_100'])
        + float(row['ndcg_at_10'])
        + float(row['mrr_at_20'])
        + float(row['candidate_upper_bound'])
        + 0.01 * float(row['effective_share'])
        - 0.01 * float(row['harmful_share'])
    )


def interpret(payload: dict[str, Any]) -> str:
    source_rows = {
        name: row for name, row in payload['summary'].items()
        if name.startswith('source:')
    }
    if not source_rows:
        return 'M1291 produced no source rows.'
    best_name, best = max(
        source_rows.items(),
        key=lambda item: score_summary(item[1]),
    )
    metric_ok = all(float(best[key]) >= -EPSILON for key in METRIC_KEYS)
    useful = any(
        float(best[key]) > EPSILON
        for key in ('recall_at_100', 'map_at_100', 'ndcg_at_10', 'mrr_at_20')
    )
    if metric_ok and useful and float(best['effective_share']) > 0.01:
        return (
            f'{best_name} is a positive action-source atom outcome. '
            'Use it as the next candidate source for native set replay.'
        )
    return (
        f'No action-source single-atom outcome is strong enough for training. '
        f'Best source is {best_name}, but it does not clear the positive '
        'metric/effective-share gate.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    source_rows = sorted(
        [
            (name, row) for name, row in payload['summary'].items()
            if name.startswith('source:')
        ],
        key=lambda item: score_summary(item[1]),
        reverse=True,
    )
    lines = [
        '# M1291 Action-Source Atom Outcome Audit',
        '',
        'M1291 changes candidate construction after M1290 showed that raw',
        'atom candidates do not make safe effective atoms observable.',
        '',
        '## Source Summary',
        '',
        '| Source | Rows | Effective | Harmful | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in source_rows:
        lines.append(
            f"| `{name}` | {row['rows']} | "
            f"{row['effective_share']:.6f} | "
            f"{row['harmful_share']:.6f} | "
            f"{fmt_delta({key: row[key] for key in METRIC_KEYS})} |"
        )
    lines.extend([
        '',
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
    sources = parse_csv(args.sources)
    rows = []
    folds = []
    processed = 0
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            collect_cub_examples(conn, args=args, dataset=dataset)
            for dataset in datasets
        ]
        for heldout in datasets:
            train_rows = [
                row for row in dataset_rows
                if row['dataset'] != heldout
            ]
            train_atoms = [
                atom_row
                for dataset_row in train_rows
                for atom_row in dataset_row['atom_rows']
            ]
            train_examples = [
                example
                for dataset_row in train_rows
                for example in dataset_row['examples']
            ]
            test_examples = [
                example
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for example in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            allowed = allowed_atoms(contrast)
            mean_delta = mean_cub_delta(train_examples, allowed, top_n=8)
            cub_predictions = cub_source_candidates(
                test_examples,
                allowed,
                contrast,
                mean_delta,
                top_n=args.source_top_n,
            )
            folds.append({
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'mean_delta_count': len(mean_delta),
                'query_count': len(test_examples),
            })
            for example in test_examples:
                source_predictions = {}
                for source in sources:
                    if source == 'cub_source_abs':
                        source_predictions[source] = cub_predictions.get(
                            query_key(example),
                            [],
                        )
                    else:
                        source_predictions[source] = action_source_candidates(
                            example,
                            allowed,
                            source=source,
                            top_n=args.source_top_n,
                        )
                for source, predictions in source_predictions.items():
                    for rank, prediction in enumerate(predictions, start=1):
                        for scale in parse_floats(args.scales):
                            outcome = evaluate_single_atom(
                                conn,
                                example=example,
                                prediction=prediction,
                                scale=scale,
                            )
                            rows.append({
                                'atom_id': int(prediction[0]),
                                'dataset': example['dataset'],
                                'delta': outcome['delta'],
                                'effective': outcome['effective'],
                                'harmful': outcome['harmful'],
                                'query_id': example['query_id'],
                                'rank': rank,
                                'scale': scale,
                                'source': f'{source}_s{scale:g}',
                            })
                processed += 1
                if (
                    args.progress_every > 0
                    and processed % args.progress_every == 0
                ):
                    print(json.dumps({
                        'outcome_rows': len(rows),
                        'processed_queries': processed,
                    }, sort_keys=True), flush=True)
    output_json = args.output_json or args.output_root / 'm1291_outcome.json'
    output_md = args.output_md or args.output_root / 'm1291_outcome.md'
    payload = {
        'config': {
            'datasets': datasets,
            'limit_queries': args.limit_queries,
            'scales': list(parse_floats(args.scales)),
            'source_top_n': args.source_top_n,
            'sources': sources,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1291_action_source_atom_outcome_v1',
        'summary': summarize_rows(rows),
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
