#!/usr/bin/env python3
"""M1252 stability audit for signed-sum query-delta transfer.

M1251 promoted all-actions top8 + signed_sum query-time delta as the best
native replay candidate.  M1252 performs the stability audit before policy
promotion: per-dataset deltas and query-level harm localization.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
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
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1251_query_delta_transfer_ablation import predictions_for_mode
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1252_signed_sum_policy_stability_v1')
POLICY_NAME = 'm1252_signed_sum_s1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit stability of signed-sum query-delta policy.',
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


def evaluate_policy_rows(
    conn: psycopg.Connection[Any],
    *,
    examples: list[dict[str, Any]],
    predictions: dict[str, list[tuple[int, float, float]]],
    scale: float,
) -> list[dict[str, Any]]:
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
        delta = metric_delta(example['baseline_metrics'], metrics)
        rows.append({
            'baseline_metrics': example['baseline_metrics'],
            'dataset': example['dataset'],
            'delta': delta,
            'metrics': metrics,
            'negative_metric_count': sum(1 for value in delta.values() if value < 0.0),
            'query_id': key,
            'selected_count': len(selected),
        })
    return rows


def dataset_summary(dataset: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = {
        key: sum(float(row['baseline_metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': 0.0,
        'query_count': len(rows),
    }
    summary = summarize_rows(rows)
    delta = metric_delta(baseline, summary)
    negative_queries = {
        key: sum(1 for row in rows if float(row['delta'][key]) < 0.0)
        for key in METRIC_KEYS
    }
    return {
        'baseline': baseline,
        'dataset': dataset,
        'delta_vs_baseline': delta,
        'negative_metric_count': sum(1 for value in delta.values() if value < 0.0),
        'negative_queries': negative_queries,
        'query_count': len(rows),
        'score': source_row(
            baseline=baseline,
            name=dataset,
            summary=summary,
        )['score'],
        'summary': summary,
    }


def worst_rows(rows: list[dict[str, Any]], *, limit: int = 30) -> list[dict[str, Any]]:
    scored = []
    for row in rows:
        harm = sum(min(float(row['delta'][key]), 0.0) for key in METRIC_KEYS)
        scored.append((harm, row))
    out = []
    for _harm, row in sorted(scored, key=lambda item: item[0])[:limit]:
        if row['negative_metric_count'] == 0:
            continue
        out.append({
            'dataset': row['dataset'],
            'delta': row['delta'],
            'negative_metric_count': row['negative_metric_count'],
            'query_id': row['query_id'],
            'selected_count': row['selected_count'],
        })
    return out


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['surface']['sources'][POLICY_NAME]
    lines = [
        '# M1252 Signed-Sum Policy Stability',
        '',
        'M1252 audits the stability of all-actions top8 + signed_sum delta,',
        'scale=1.0, before native policy promotion.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        (
            f'| `{POLICY_NAME}` | '
            f'{macro["summary"]["mean_selected_count"]:.3f} | '
            f'{macro["negative_metric_count"]} | '
            f'{fmt_delta(macro["delta_vs_baseline"])} | '
            f'{macro["score"]:.6f} |'
        ),
        '',
        '## Per-Dataset Delta',
        '',
        '| Dataset | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in sorted(payload['dataset_summaries'], key=lambda item: item['dataset']):
        lines.append(
            f'| `{row["dataset"]}` | {row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | {row["score"]:.6f} |'
        )
    neg = payload['query_negative_counts']
    lines.extend([
        '',
        '## Query-Level Negative Counts',
        '',
        '| Metric | NegativeQueries |',
        '| --- | ---: |',
    ])
    for key in METRIC_KEYS:
        lines.append(f'| `{key}` | {neg.get(key, 0)} |')
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    macro = payload['surface']['sources'][POLICY_NAME]
    bad_datasets = [
        row['dataset']
        for row in payload['dataset_summaries']
        if row['negative_metric_count'] > 0
    ]
    if macro['negative_metric_count'] == 0 and len(bad_datasets) <= 4:
        return (
            'The policy is macro-safe and has limited per-dataset regressions. '
            'Promote it as the next native policy candidate, but inspect the '
            'listed regressing datasets before engineering default adoption.'
        )
    if macro['negative_metric_count'] == 0:
        return (
            'The policy is macro-safe but has broad per-dataset instability. '
            'Use it as a training signal, not a default policy yet.'
        )
    return (
        'The policy is not macro-safe.  Do not promote it.'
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
        all_rows = []
        dataset_summaries = []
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
            predictions = predictions_for_mode(
                test_examples,
                allowed,
                mean_delta={},
                mode='signed_sum',
            )
            rows = evaluate_policy_rows(
                conn,
                examples=test_examples,
                predictions=predictions,
                scale=1.0,
            )
            all_rows.extend(rows)
            dataset_summaries.append(dataset_summary(heldout, rows))
            folds.append({
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'query_count': len(test_examples),
            })
    summary = summarize_rows(all_rows)
    query_negative_counts = {
        key: sum(1 for row in all_rows if float(row['delta'][key]) < 0.0)
        for key in METRIC_KEYS
    }
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
        POLICY_NAME: source_row(
            baseline=baseline,
            name=POLICY_NAME,
            summary=summary,
        ),
    }
    output_json = args.output_json or (
        args.output_root / 'm1252_signed_sum_policy_stability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1252_signed_sum_policy_stability.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'dataset_summaries': dataset_summaries,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_negative_counts': query_negative_counts,
        'schema': 'm1252_signed_sum_policy_stability_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
        'worst_rows': worst_rows(all_rows),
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
        'macro': payload['surface']['sources'][POLICY_NAME],
        'markdown': payload['outputs']['markdown'],
        'query_negative_counts': payload['query_negative_counts'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
