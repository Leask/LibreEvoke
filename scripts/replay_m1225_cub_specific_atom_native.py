#!/usr/bin/env python3
"""M1225 native replay for the M1224 CUB-specific atom teacher.

M1224 found a much cleaner support-aware target/harm surface.  M1225 performs
the bounded conversion test: replay only the rule-based source-abs top8
selector through the native retrieval path.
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
from audit_m1220_retrieval_conditioned_atom_observability import score_rule
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1225_cub_specific_atom_native_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1224 CUB-specific atom selector natively.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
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
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def query_atom_map(query: QueryAtoms) -> dict[int, float]:
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(query.atom_ids, query.atom_impacts)
        if float(impact) != 0.0
    }


def mean_cub_delta(
    examples: list[dict[str, Any]],
    allowed: set[int],
    *,
    top_n: int,
) -> dict[int, float]:
    sums: Counter[int] = Counter()
    counts: Counter[int] = Counter()
    for example in examples:
        for row in top_cub_target_rows(example, allowed, top_n=top_n):
            atom_id = int(row['atom_id'])
            sums[atom_id] += float(row['delta'])
            counts[atom_id] += 1.0
    return {
        atom_id: sums[atom_id] / max(counts[atom_id], 1.0)
        for atom_id in sums
    }


def select_source_abs(
    rows: list[dict[str, Any]],
    mean_delta: dict[int, float],
    *,
    top_n: int,
) -> dict[str, list[tuple[int, float, float]]]:
    by_query: dict[str, list[tuple[float, int]]] = {}
    for row in rows:
        atom_id = int(row['atom_id'])
        if atom_id not in mean_delta:
            continue
        query_key = f'{row["dataset"]}:{row["query_id"]}'
        by_query.setdefault(query_key, []).append((
            score_rule(row, 'source_abs'),
            atom_id,
        ))
    out = {}
    for query_key, values in by_query.items():
        ranked = sorted(values, key=lambda item: (-item[0], item[1]))[:top_n]
        out[query_key] = [
            (atom_id, score, mean_delta[atom_id])
            for score, atom_id in ranked
        ]
    return out


def generated_query(
    base_query: QueryAtoms,
    predictions: list[tuple[int, float, float]],
    *,
    scale: float,
) -> QueryAtoms:
    weights = query_atom_map(base_query)
    original_atoms = set(weights)
    for atom_id, _score, delta in predictions:
        weights[atom_id] = weights.get(atom_id, 0.0) + scale * float(delta)
    ordered = sorted(
        weights.items(),
        key=lambda item: (
            item[0] not in original_atoms,
            -abs(item[1]),
            item[0],
        ),
    )
    return QueryAtoms(
        atom_ids=[atom_id for atom_id, _value in ordered],
        atom_impacts=[value for _atom_id, value in ordered],
        query_id=base_query.query_id,
        text=base_query.text,
    )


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
    predictions_by_query: dict[str, list[tuple[int, float, float]]],
    scale: float,
) -> dict[str, Any]:
    rows = []
    for example in examples:
        query_key = f'{example["dataset"]}:{example["query_id"]}'
        predictions = predictions_by_query.get(query_key, [])
        if not predictions:
            metrics = example['baseline_metrics']
        else:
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
            metrics = metrics_for_query(
                docs,
                example['context']['qrels'],
                candidate_k=1000,
            )
        rows.append({
            'dataset': example['dataset'],
            'metrics': metrics,
            'query_id': query_key,
            'selected_count': len(predictions),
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
        '# M1225 CUB-Specific Atom Native Replay',
        '',
        'M1225 replays only the M1224 `rule_source_abs_top8` selector.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro',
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
    lines.extend(['', '## Interpretation', '', interpretation(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    candidates = [
        row for name, row in payload['surface']['sources'].items()
        if name.startswith('m1225_')
    ]
    if not candidates:
        return 'No M1225 replay variants were evaluated.'
    best = max(candidates, key=lambda row: row['score'])
    if best['negative_metric_count'] == 0 and best['score'] > 0.0:
        return (
            'CUB-specific atom observability transfers to native metrics.  '
            'This route can be expanded.'
        )
    return (
        'CUB-specific atom observability does not transfer safely to native '
        'metrics yet.  Use the signal for training objective design instead.'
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
            row
            for dataset_row in dataset_rows
            for row in dataset_row['examples']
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
            train_examples = [
                row
                for dataset_row in train_rows
                for row in dataset_row['examples']
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            allowed = allowed_atoms(contrast)
            test_candidates = candidate_rows(test_examples, allowed, contrast)
            mean_delta = mean_cub_delta(train_examples, allowed, top_n=8)
            predictions = select_source_abs(
                test_candidates,
                mean_delta,
                top_n=8,
            )
            fold_info = {
                'allowed_atom_count': len(allowed),
                'heldout_dataset': heldout,
                'mean_delta_count': len(mean_delta),
                'query_count': len(test_examples),
                'selected_query_count': len(predictions),
                'test_candidate_count': len(test_candidates),
            }
            for scale in (0.5, 1.0):
                name = f'm1225_cub_source_abs_top8_s{scale:g}'
                result = evaluate_predictions(
                    conn,
                    examples=test_examples,
                    predictions_by_query=predictions,
                    scale=scale,
                )
                variant_rows.setdefault(name, []).extend(result['rows'])
                fold_info[name] = result['summary']
            folds.append(fold_info)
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
        args.output_root / 'm1225_cub_specific_atom_native.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1225_cub_specific_atom_native.md'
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
        'schema': 'm1225_cub_specific_atom_native_v1',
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
