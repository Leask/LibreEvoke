#!/usr/bin/env python3
"""M1317 two-stage native replay over one unified posting index.

M1316 showed that candidate upper bound and NDCG need incompatible value
pressure in a single query vector. M1317 tests whether the native path improves
when candidate generation and final ranking use different query vectors while
sharing the same unified-posting index.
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
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import candidate_rows
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1237_native_doc_support_atom_observability import build_support_maps
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1250_low_action_reserve_native import summarize_rows
from replay_m1278_clean_compiler_native import selected_rows_by_threshold
from replay_m1316_two_tier_value_native import build_two_tier_predictions
from replay_m1316_two_tier_value_native import prefix_predictions
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1277_clean_objective_compiler_smoke import choose_threshold
from train_m1277_clean_objective_compiler_smoke import feature_names
from train_m1277_clean_objective_compiler_smoke import predict_prob
from train_m1277_clean_objective_compiler_smoke import target_harm_by_rows
from train_m1277_clean_objective_compiler_smoke import train_model

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1317_two_stage_native_smoke_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Two-stage native replay with shared unified-posting index.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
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


def prefix_only_predictions(
    prefix: dict[str, list[dict[str, Any]]],
    *,
    geometry: str,
) -> dict[str, list[tuple[int, float, float]]]:
    return {
        key: prefix_predictions(rows, geometry=geometry)
        for key, rows in prefix.items()
    }


def rows_for_predictions(
    conn: psycopg.Connection[Any],
    example: dict[str, Any],
    predictions: list[tuple[int, float, float]],
) -> list[dict[str, Any]]:
    query = example['context']['query']
    if predictions:
        query = generated_query(query, predictions, scale=1.0)
    return query_native_hybrid_feature_rows(
        conn,
        args=example['context']['eval_args'],
        doc_ord_map_table=example['doc_ord_map_table'],
        query=query,
    )


def two_stage_order(
    candidate_rows: list[dict[str, Any]],
    ranking_rows: list[dict[str, Any]],
    *,
    candidate_rank_weight: float = 0.0,
    preserve_top_k: int = 0,
) -> list[str]:
    candidate_order = [
        str(row['doc_id'])
        for row in baseline_order(candidate_rows)
    ]
    if preserve_top_k >= len(candidate_order):
        return candidate_order
    candidate_set = set(candidate_order)
    rank_pos = {
        str(row['doc_id']): index
        for index, row in enumerate(baseline_order(ranking_rows))
        if str(row['doc_id']) in candidate_set
    }
    candidate_pos = {
        doc_id: index
        for index, doc_id in enumerate(candidate_order)
    }
    preserved = candidate_order[:max(preserve_top_k, 0)]
    tail = candidate_order[max(preserve_top_k, 0):]
    return preserved + sorted(
        tail,
        key=lambda doc_id: (
            rank_pos.get(doc_id, 1_000_000_000)
            + candidate_rank_weight * candidate_pos[doc_id],
            candidate_pos[doc_id],
            doc_id,
        ),
    )


def evaluate_two_stage(
    conn: psycopg.Connection[Any],
    *,
    candidate_predictions: dict[str, list[tuple[int, float, float]]],
    examples: list[dict[str, Any]],
    ranking_predictions: dict[str, list[tuple[int, float, float]]],
) -> dict[str, Any]:
    rows = []
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        cand = candidate_predictions.get(key, [])
        rank = ranking_predictions.get(key, [])
        candidate_feature_rows = rows_for_predictions(conn, example, cand)
        ranking_feature_rows = rows_for_predictions(conn, example, rank)
        docs = two_stage_order(candidate_feature_rows, ranking_feature_rows)
        metrics = metrics_for_query(
            docs,
            example['context']['qrels'],
            candidate_k=1000,
        )
        rows.append({
            'candidate_selected_count': len(cand),
            'dataset': example['dataset'],
            'metrics': metrics,
            'query_id': key,
            'selected_count': len(rank),
        })
    return {
        'rows': rows,
        'summary': summarize_rows(rows),
    }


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
        '# M1317 Two-Stage Native Replay',
        '',
        'M1317 uses M1314 fill4 for candidate generation and a separate',
        'rank-safe query vector for final ordering within that candidate pool.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '| Variant | RankAtoms | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            f'| `{row["variant"]}` | '
            f'{row["summary"]["mean_selected_count"]:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    candidates = [
        row for name, row in payload['surface']['sources'].items()
        if name.startswith('m1317_two_stage_')
    ]
    clean = [row for row in candidates if row['negative_metric_count'] == 0]
    if clean:
        best = max(clean, key=lambda row: row['score'])
        return (
            f'{best["variant"]} is macro-safe on the smoke. Run row anatomy '
            'before broader replay.'
        )
    best = max(candidates, key=lambda row: row['score'], default=None)
    if best:
        return (
            f'{best["variant"]} is best but still not macro-safe. If harm is '
            'only tiny NDCG/CUB, inspect before deciding.'
        )
    return 'No two-stage candidate was evaluated.'


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        support_maps = build_support_maps(conn, dataset_rows=dataset_rows)
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        variant_rows: dict[str, list[dict[str, Any]]] = {}
        folds = []
        for heldout in datasets:
            train_dataset_rows = [
                row for row in dataset_rows if row['dataset'] != heldout
            ]
            test_dataset_rows = [
                row for row in dataset_rows if row['dataset'] == heldout
            ]
            train_atoms = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['atom_rows']
            ]
            train_examples = [
                row
                for dataset_row in train_dataset_rows
                for row in dataset_row['examples']
            ]
            test_examples = [
                row
                for dataset_row in test_dataset_rows
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            fold_allowed = allowed_atoms(contrast)
            train_rows = candidate_rows(train_examples, fold_allowed, contrast)
            test_rows = candidate_rows(test_examples, fold_allowed, contrast)
            names = feature_names(train_rows)
            model = train_model(train_rows, names)
            train_targets, train_harms = target_harm_by_rows(train_rows)
            train_probs = predict_prob(model, train_rows, names)
            threshold, train_summary = choose_threshold(
                train_rows,
                train_probs,
                harms=train_harms,
                max_per_query=3,
                targets=train_targets,
            )
            test_probs = predict_prob(model, test_rows, names)
            prefix = selected_rows_by_threshold(
                test_rows,
                test_probs,
                max_per_query=3,
                threshold=threshold,
            )
            candidate_predictions = build_two_tier_predictions(
                prefix,
                test_rows,
                support_maps,
                fill_scale=1.0,
                fill_to=4,
                prefix_geometry='uniform_l1',
            )
            variants = {
                'm1317_two_stage_rank_prefix_uniform_l1': (
                    prefix_only_predictions(prefix, geometry='uniform_l1')
                ),
                'm1317_two_stage_rank_fill_fs0p25': build_two_tier_predictions(
                    prefix,
                    test_rows,
                    support_maps,
                    fill_scale=0.25,
                    fill_to=4,
                    prefix_geometry='uniform_l1',
                ),
                'm1317_two_stage_rank_fill_fs0p5': build_two_tier_predictions(
                    prefix,
                    test_rows,
                    support_maps,
                    fill_scale=0.5,
                    fill_to=4,
                    prefix_geometry='uniform_l1',
                ),
                'm1317_two_stage_rank_fill_fs1p0': candidate_predictions,
            }
            fold = {
                'heldout_dataset': heldout,
                'prefix_selected_count': sum(len(value) for value in prefix.values()),
                'query_count': len(test_examples),
                'threshold': threshold,
                'train_summary': train_summary,
            }
            for name, predictions in variants.items():
                result = evaluate_two_stage(
                    conn,
                    candidate_predictions=candidate_predictions,
                    examples=test_examples,
                    ranking_predictions=predictions,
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
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summarize_rows(rows),
        )
    output_json = args.output_json or args.output_root / 'm1317_native.json'
    output_md = args.output_md or args.output_root / 'm1317_native.md'
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1317_two_stage_native_v1',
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
