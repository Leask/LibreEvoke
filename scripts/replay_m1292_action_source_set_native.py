#!/usr/bin/env python3
"""Replay action-aware atom sources as coordinated sets.

M1291 showed that action-aware atoms are not reliable single-atom labels.
M1292 tests whether the same sources work as coordinated query-local posting
sets, matching the lesson from M1251 signed-sum replay.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m1291_action_source_atom_outcome import action_source_candidates
from audit_m1291_action_source_atom_outcome import cub_source_candidates
from audit_m1291_action_source_atom_outcome import parse_floats
from audit_m1291_action_source_atom_outcome import query_key
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1225_cub_specific_atom_native import mean_cub_delta
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1292_action_source_set_native_v1')
EPSILON = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay action-source atom sets natively.',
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
    parser.add_argument('--scales', default='0.5,1.0')
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=20)
    return parser.parse_args()


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {key: 0.0 for key in METRIC_KEYS} | {
            'mean_selected_count': 0.0,
            'query_count': 0,
        }
    return {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': (
            sum(float(row['selected_count']) for row in rows) / len(rows)
        ),
        'query_count': len(rows),
    }


def summarize_baseline(examples: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [
        {
            'metrics': example['baseline_metrics'],
            'selected_count': 0,
        }
        for example in examples
    ]
    return summarize_metrics(rows)


def evaluate_set(
    conn: psycopg.Connection[Any],
    *,
    example: dict[str, Any],
    predictions: list[tuple[int, float, float]],
    scale: float,
) -> dict[str, Any]:
    if not predictions:
        return {
            'docs': example['baseline_docs'],
            'metrics': example['baseline_metrics'],
        }
    query = generated_query(
        example['context']['query'],
        predictions,
        scale=scale,
    )
    feature_rows = query_native_hybrid_feature_rows(
        conn,
        args=example['context']['eval_args'],
        doc_ord_map_table=example['doc_ord_map_table'],
        query=query,
    )
    docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
    return {
        'docs': docs,
        'metrics': metrics_for_query(
            docs,
            example['context']['qrels'],
            candidate_k=1000,
        ),
    }


def top_overlap(base: list[str], variant: list[str], k: int) -> float:
    if not base:
        return 0.0
    return len(set(base[:k]) & set(variant[:k])) / max(1, min(k, len(base)))


def source_predictions_for_fold(
    *,
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
    examples: list[dict[str, Any]],
    mean_delta: dict[int, float],
    source: str,
    top_n: int,
) -> dict[str, list[tuple[int, float, float]]]:
    if source == 'cub_source_abs':
        return cub_source_candidates(
            examples,
            allowed,
            contrast,
            mean_delta,
            top_n=top_n,
        )
    return {
        query_key(example): action_source_candidates(
            example,
            allowed,
            source=source,
            top_n=top_n,
        )
        for example in examples
    }


def source_score(delta: dict[str, float], neg_count: int) -> float:
    return (
        sum(float(delta[key]) for key in METRIC_KEYS)
        - 0.01 * float(neg_count)
    )


def interpret(payload: dict[str, Any]) -> str:
    variants = {
        name: row for name, row in payload['surface']['sources'].items()
        if name != 'baseline'
    }
    if not variants:
        return 'M1292 produced no source variants.'
    best_name, best = max(
        variants.items(),
        key=lambda item: item[1]['score'],
    )
    delta = best['delta_vs_baseline']
    metric_ok = all(float(delta[key]) >= -EPSILON for key in METRIC_KEYS)
    useful = any(float(delta[key]) > EPSILON for key in METRIC_KEYS)
    if metric_ok and useful:
        return (
            f'{best_name} is a positive set-level source candidate.  Expand it '
            'to shared15 or add a constrained source objective around this '
            'set construction.'
        )
    return (
        f'No set-level source is safe-positive.  Best is {best_name}, but it '
        'does not clear the all-metric non-negative gate.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        [
            row for name, row in payload['surface']['sources'].items()
            if name != 'baseline'
        ],
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1292 Action-Source Set Native Replay',
        '',
        'M1292 replays action-aware atom sources as coordinated sets.',
        '',
        '## Source Summary',
        '',
        '| Variant | Selected | NegMetrics | Top95 | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            f"| `{row['variant']}` | "
            f"{row['summary']['mean_selected_count']:.3f} | "
            f"{row['negative_metric_count']} | "
            f"{row['mean_top95']:.6f} | "
            f"{fmt_delta(row['delta_vs_baseline'])} | "
            f"{row['score']:.6f} |"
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
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    folds = []
    processed = 0
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            collect_cub_examples(conn, args=args, dataset=dataset)
            for dataset in datasets
        ]
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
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
            folds.append({
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'mean_delta_count': len(mean_delta),
                'query_count': len(test_examples),
            })
            predictions_by_source = {
                source: source_predictions_for_fold(
                    allowed=allowed,
                    contrast=contrast,
                    examples=test_examples,
                    mean_delta=mean_delta,
                    source=source,
                    top_n=args.source_top_n,
                )
                for source in sources
            }
            for example in test_examples:
                key = query_key(example)
                for source, predictions in predictions_by_source.items():
                    selected = predictions.get(key, [])
                    for scale in parse_floats(args.scales):
                        outcome = evaluate_set(
                            conn,
                            example=example,
                            predictions=selected,
                            scale=scale,
                        )
                        variant = f'{source}_top{args.source_top_n}_s{scale:g}'
                        variant_rows.setdefault(variant, []).append({
                            'dataset': example['dataset'],
                            'metrics': outcome['metrics'],
                            'query_id': key,
                            'selected_count': len(selected),
                            'top95': top_overlap(
                                example['baseline_docs'],
                                outcome['docs'],
                                95,
                            ),
                        })
                processed += 1
                if (
                    args.progress_every > 0
                    and processed % args.progress_every == 0
                ):
                    print(json.dumps({
                        'processed_queries': processed,
                    }, sort_keys=True), flush=True)
    source_rows = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for name, rows in variant_rows.items():
        summary = summarize_metrics(rows)
        row = source_row(
            baseline=baseline,
            name=name,
            summary=summary,
        )
        delta = row['delta_vs_baseline']
        row['negative_metric_count'] = sum(
            1 for key in METRIC_KEYS
            if float(delta[key]) < -EPSILON
        )
        row['score'] = source_score(delta, row['negative_metric_count'])
        row['mean_top95'] = sum(float(item['top95']) for item in rows) / len(rows)
        source_rows[name] = row
    output_json = args.output_json or args.output_root / 'm1292_native.json'
    output_md = args.output_md or args.output_root / 'm1292_native.md'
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
        'schema': 'm1292_action_source_set_native_v1',
        'surface': {
            'baseline': baseline,
            'sources': source_rows,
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
