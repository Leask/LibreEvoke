#!/usr/bin/env python3
"""Run M674 native same-query BM25 rescue preserve-top-k sweep."""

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

from compile_m603_native_surface_matrix import compile_surface
from compile_m603_native_surface_matrix import parse_csv
from compile_m603_native_surface_matrix import render_markdown
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import guard_result
from evaluate_m673_native_bm25_rescue_pg import m670_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_m673_native_bm25_rescue_pg import render_markdown as render_m673
from evaluate_m673_native_bm25_rescue_pg import summarize
from evaluate_m673_native_bm25_rescue_pg import write_eval_style_outputs
from evaluate_p1_native_atoms_pg import DEFAULT_DSN
from evaluate_p1_native_atoms_pg import filter_query_atoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from evaluate_p1_native_atoms_pg import parse_query_atoms
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from evaluate_p1_native_atoms_pg import read_query_ids


DATASETS = (
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
)
DEFAULT_OUTPUT_ROOT_M674 = Path('runs/m674_native_bm25_rescue_sweep_v1')
DEFAULT_QUERY_ATOMS_ROOT = Path('runs/m603_p1_product_atoms_shared15_v1')
DEFAULT_BASELINE_ROOT = Path('runs/m603_p1_native_shared15_baselines_v1')
DEFAULT_SHARED15_SCHEMA = 'ii42_shared15'

METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M674 native BM25 rescue preserve-top-k sweep.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--preserve-top-k', default='95,96,97,98,99')
    parser.add_argument('--baseline-root', type=Path, default=DEFAULT_BASELINE_ROOT)
    parser.add_argument('--query-atoms-root', type=Path, default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT_M674)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--fail-fast', action='store_true')
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    parsed = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not parsed:
        raise ValueError('expected at least one integer')
    return parsed


def relation_suffix(dataset: str) -> str:
    return dataset.replace('-', '_')


def m670_source(k_value: int) -> str:
    return f'P1-a0125+M670-k{k_value}'


def surface_for(k_value: int) -> str:
    return f'm674_shared15_k{k_value}'


def metric_delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in METRIC_KEYS
    }


def build_eval_args(
    args: argparse.Namespace,
    *,
    dataset: str,
    preserve_top_k: int,
) -> argparse.Namespace:
    suffix = relation_suffix(dataset)
    output_dir = args.output_root / f'k{preserve_top_k}'
    return argparse.Namespace(
        baseline_source_label='P1-a0125',
        base_schema=args.base_schema,
        bm25_candidate_k=args.bm25_candidate_k,
        bm25_index_regclass=(
            f'{args.base_schema}.docs_{suffix}_bm25_idx'
        ),
        bm25_normalizer='zscore',
        bm25_weight=args.bm25_weight,
        dataset=dataset,
        doc_atom_table=f'ii42_p1_shared15.{suffix}_p1_a0125_atoms',
        docs_table=f'{args.base_schema}.docs_{suffix}',
        dsn=args.dsn,
        eval_root=args.eval_root or args.output_root / 'evals',
        fusion='score',
        index_regclass=f'{args.base_schema}.docs_{suffix}_p1_a0125_idx',
        k=args.k,
        limit_queries=args.limit_queries,
        output_json=output_dir / f'{dataset}_m674_k{preserve_top_k}.json',
        output_md=output_dir / f'{dataset}_m674_k{preserve_top_k}.md',
        output_root=args.output_root,
        preserve_top_k=preserve_top_k,
        query_atoms_jsonl=(
            args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
        ),
        query_id_field='id',
        query_ids_file=None,
        rrf_k=60.0,
        semantic_candidate_k=args.semantic_candidate_k,
        semantic_normalizer='zscore',
        semantic_weight=args.semantic_weight,
        source_label=m670_source(preserve_top_k),
        surface=surface_for(preserve_top_k),
    )


def build_compile_args(
    args: argparse.Namespace,
    *,
    datasets: list[str],
    preserve_top_k: int,
) -> argparse.Namespace:
    surface = surface_for(preserve_top_k)
    source = m670_source(preserve_top_k)
    return argparse.Namespace(
        baseline_root=args.baseline_root,
        clean_heldout_datasets='',
        datasets=','.join(datasets),
        default_split='seen_regression',
        eval_root=args.eval_root or args.output_root / 'evals',
        output_json=args.output_root / f'{surface}_matrix.json',
        output_md=args.output_root / f'{surface}_matrix.md',
        seen_datasets=','.join(datasets),
        sources=f'P1-a0125,{source}',
        surface=surface,
    )


def payload_for_k(
    *,
    baseline_query_rows: list[dict[str, Any]],
    baseline_summary: dict[str, Any],
    candidate_query_rows: list[dict[str, Any]],
    dataset: str,
    elapsed_seconds: float,
    eval_args: argparse.Namespace,
    feature_row_count: int,
) -> dict[str, Any]:
    candidate_summary = summarize(candidate_query_rows)
    guard = guard_result(
        baseline=baseline_summary,
        candidate=candidate_summary,
    )
    return {
        'baseline': {
            'query_rows': baseline_query_rows,
            'summary': baseline_summary,
        },
        'baseline_source_label': eval_args.baseline_source_label,
        'candidate': {
            'query_rows': candidate_query_rows,
            'summary': candidate_summary,
        },
        'config': {
            'bm25_candidate_k': eval_args.bm25_candidate_k,
            'bm25_weight': eval_args.bm25_weight,
            'fusion': eval_args.fusion,
            'k': eval_args.k,
            'preserve_top_k': eval_args.preserve_top_k,
            'semantic_candidate_k': eval_args.semantic_candidate_k,
            'semantic_weight': eval_args.semantic_weight,
        },
        'created_at_unix': time.time(),
        'dataset': dataset,
        'elapsed_seconds': elapsed_seconds,
        'eval_style_outputs': write_eval_style_outputs(
            args=eval_args,
            baseline_summary=baseline_summary,
            candidate_summary=candidate_summary,
        ),
        'feature_row_count': feature_row_count,
        'guard': guard,
        'schema': 'm674_native_bm25_rescue_sweep_eval_v1',
        'source_label': eval_args.source_label,
        'surface': eval_args.surface,
    }


def write_payload(
    *,
    eval_args: argparse.Namespace,
    payload: dict[str, Any],
) -> None:
    eval_args.output_json.parent.mkdir(parents=True, exist_ok=True)
    eval_args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_m673(eval_args.output_md, payload)


def load_existing_eval(
    args: argparse.Namespace,
    *,
    dataset: str,
    preserve_top_k: int,
) -> dict[str, Any] | None:
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=preserve_top_k,
    )
    if not eval_args.output_json.exists():
        return None
    return json.loads(eval_args.output_json.read_text(encoding='utf-8'))


def run_dataset_sweep(
    args: argparse.Namespace,
    *,
    dataset: str,
    preserve_values: list[int],
) -> list[dict[str, Any]]:
    if args.skip_existing:
        loaded = [
            load_existing_eval(
                args,
                dataset=dataset,
                preserve_top_k=preserve_top_k,
            )
            for preserve_top_k in preserve_values
        ]
        if all(payload is not None for payload in loaded):
            return [
                eval_run_row(
                    payload=payload,
                    preserve_top_k=preserve_top_k,
                    eval_args=build_eval_args(
                        args,
                        dataset=dataset,
                        preserve_top_k=preserve_top_k,
                    ),
                )
                for payload, preserve_top_k in zip(
                    loaded,
                    preserve_values,
                    strict=True,
                )
                if payload is not None
            ]

    started = time.monotonic()
    base_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=preserve_values[0],
    )
    queries = parse_query_atoms(
        base_args.query_atoms_jsonl,
        id_field=base_args.query_id_field,
    )
    queries = filter_query_atoms(
        queries,
        query_ids=read_query_ids(base_args.query_ids_file),
    )
    if base_args.limit_queries > 0:
        queries = queries[:base_args.limit_queries]

    baseline_query_rows: list[dict[str, Any]] = []
    candidate_query_rows = {
        preserve_top_k: []
        for preserve_top_k in preserve_values
    }
    feature_row_count = 0
    with psycopg.connect(base_args.dsn) as conn:
        doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=base_args)
        qrels = load_qrels(
            conn,
            schema=base_args.base_schema,
            dataset=dataset,
        )
        for query in queries:
            if query.query_id not in qrels:
                continue
            feature_rows = query_native_hybrid_feature_rows(
                conn,
                args=base_args,
                doc_ord_map_table=doc_ord_map_table,
                query=query,
            )
            feature_row_count += len(feature_rows)
            baseline_docs = [
                row['doc_id']
                for row in baseline_order(feature_rows)
            ]
            baseline_query_rows.append({
                'candidate_count': len(baseline_docs),
                'metrics': metrics_for_query(
                    baseline_docs,
                    qrels[query.query_id],
                    candidate_k=base_args.k,
                ),
                'query_id': query.query_id,
            })
            for preserve_top_k in preserve_values:
                candidate_docs = [
                    row['doc_id']
                    for row in m670_order(
                        feature_rows,
                        preserve_top_k=preserve_top_k,
                    )
                ]
                candidate_query_rows[preserve_top_k].append({
                    'candidate_count': len(candidate_docs),
                    'metrics': metrics_for_query(
                        candidate_docs,
                        qrels[query.query_id],
                        candidate_k=base_args.k,
                    ),
                    'query_id': query.query_id,
                })

    baseline_summary = summarize(baseline_query_rows)
    eval_runs = []
    elapsed_seconds = time.monotonic() - started
    for preserve_top_k in preserve_values:
        eval_args = build_eval_args(
            args,
            dataset=dataset,
            preserve_top_k=preserve_top_k,
        )
        payload = payload_for_k(
            baseline_query_rows=baseline_query_rows,
            baseline_summary=baseline_summary,
            candidate_query_rows=candidate_query_rows[preserve_top_k],
            dataset=dataset,
            elapsed_seconds=elapsed_seconds,
            eval_args=eval_args,
            feature_row_count=feature_row_count,
        )
        write_payload(eval_args=eval_args, payload=payload)
        eval_runs.append(eval_run_row(
            payload=payload,
            preserve_top_k=preserve_top_k,
            eval_args=eval_args,
        ))
    return eval_runs


def eval_run_row(
    *,
    eval_args: argparse.Namespace,
    payload: dict[str, Any],
    preserve_top_k: int,
) -> dict[str, Any]:
    return {
        'dataset': payload['dataset'],
        'guard': payload['guard'],
        'output_json': str(eval_args.output_json),
        'output_md': str(eval_args.output_md),
        'preserve_top_k': preserve_top_k,
        'query_count': payload['candidate']['summary']['query_count'],
    }


def compile_one_matrix(
    args: argparse.Namespace,
    *,
    datasets: list[str],
    preserve_top_k: int,
) -> dict[str, Any]:
    matrix_args = build_compile_args(
        args,
        datasets=datasets,
        preserve_top_k=preserve_top_k,
    )
    payload = compile_surface(matrix_args)
    matrix_args.output_json.parent.mkdir(parents=True, exist_ok=True)
    matrix_args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(matrix_args.output_md, payload)
    payload['matrix_json'] = str(matrix_args.output_json)
    payload['matrix_md'] = str(matrix_args.output_md)
    return payload


def find_source_row(
    matrix: dict[str, Any],
    *,
    dataset: str,
    source: str,
) -> dict[str, Any]:
    for row in matrix['rows']:
        if row['dataset'] == dataset and row['source'] == source:
            return row
    raise KeyError(f'missing {source} row for {dataset}')


def row_harms(
    matrix: dict[str, Any],
    *,
    datasets: list[str],
    preserve_top_k: int,
    eps: float = 1.0e-12,
) -> list[dict[str, Any]]:
    harms = []
    source = m670_source(preserve_top_k)
    for dataset in datasets:
        baseline = find_source_row(
            matrix,
            dataset=dataset,
            source='P1-a0125',
        )['summary']
        candidate = find_source_row(
            matrix,
            dataset=dataset,
            source=source,
        )['summary']
        delta = metric_delta(baseline, candidate)
        failed = [
            key
            for key in ('ndcg_at_10', 'mrr_at_20')
            if delta[key] < -eps
        ]
        if abs(delta['candidate_upper_bound']) > eps:
            failed.append('candidate_upper_bound')
        if failed:
            harms.append({
                'dataset': dataset,
                'delta': delta,
                'failed': failed,
            })
    return harms


def summarize_k(
    *,
    datasets: list[str],
    matrix: dict[str, Any],
    preserve_top_k: int,
) -> dict[str, Any]:
    source = m670_source(preserve_top_k)
    baseline = matrix['macro']['P1-a0125']
    candidate = matrix['macro'][source]
    delta = metric_delta(baseline, candidate)
    harms = row_harms(
        matrix,
        datasets=datasets,
        preserve_top_k=preserve_top_k,
    )
    identity = matrix['query_identity_consistency']
    accepted = (
        identity.get('consistent') is True
        and not harms
        and abs(delta['candidate_upper_bound']) <= 1.0e-12
        and delta['recall_at_100'] > 0.0
        and delta['map_at_100'] >= -1.0e-12
        and delta['ndcg_at_10'] >= -1.0e-12
        and delta['mrr_at_20'] >= -1.0e-12
    )
    return {
        'accepted': accepted,
        'dataset_harms': harms,
        'macro_delta_vs_p1_a0125': delta,
        'matrix_json': matrix['matrix_json'],
        'matrix_md': matrix['matrix_md'],
        'preserve_top_k': preserve_top_k,
        'query_identity_consistency': identity,
        'source': source,
    }


def best_accepted(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    accepted = [row for row in rows if row['accepted']]
    if not accepted:
        return None
    return sorted(
        accepted,
        key=lambda row: (
            row['macro_delta_vs_p1_a0125']['recall_at_100'],
            row['macro_delta_vs_p1_a0125']['map_at_100'],
            row['preserve_top_k'],
        ),
        reverse=True,
    )[0]


def render_summary_markdown(path: Path, payload: dict[str, Any]) -> None:
    best = payload.get('best_accepted')
    lines = [
        '# M674 Native BM25 Rescue Sweep',
        '',
        f"- Datasets: `{', '.join(payload['datasets'])}`",
        f"- preserve_top_k grid: `{payload['preserve_top_k']}`",
        f"- best accepted: `{best['preserve_top_k'] if best else 'none'}`",
        f"- failures: `{len(payload['failures'])}`",
        '',
        '## Sweep Macro Delta vs P1-a0125',
        '',
        '| preserve_top_k | Accepted | dCUB | dRecall@100 | dMAP@100 | '
        'dNDCG@10 | dMRR@20 | Row harms |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['sweep']:
        delta = row['macro_delta_vs_p1_a0125']
        lines.append(
            f"| {row['preserve_top_k']} | `{row['accepted']}` | "
            f"{delta['candidate_upper_bound']:+.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{len(row['dataset_harms'])} |"
        )
    lines.extend([
        '',
        '## Conclusion',
        '',
        conclusion(payload),
    ])
    if payload['failures']:
        lines.extend([
            '',
            '## Failures',
            '',
        ])
        for failure in payload['failures']:
            lines.append(
                f"- k={failure['preserve_top_k']} "
                f"dataset=`{failure.get('dataset', '-')}`: "
                f"{failure['error']}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def conclusion(payload: dict[str, Any]) -> str:
    best = payload.get('best_accepted')
    if best is None:
        return (
            'No preserve-top-k setting survived the M674 broader native '
            'same-query gate.  Stop this deterministic tail rescue family '
            'and return to first-stage or richer second-stage scoring.'
        )
    delta = best['macro_delta_vs_p1_a0125']
    return (
        f"M674 keeps the deterministic tail rescue route alive at "
        f"`preserve_top_k={best['preserve_top_k']}`.  It improves macro "
        f"Recall@100 by `{delta['recall_at_100']:+.6f}` and MAP@100 by "
        f"`{delta['map_at_100']:+.6f}` without CUB, NDCG@10, or MRR@20 "
        'regression on the evaluated native rows.  The next step is to use '
        'this as a bounded scorer component, not to mutate the P1 encoder.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    preserve_values = parse_ints(args.preserve_top_k)
    eval_runs = []
    matrices = []
    failures = []

    if not args.compile_only:
        for dataset in datasets:
            try:
                eval_runs.extend(run_dataset_sweep(
                    args,
                    dataset=dataset,
                    preserve_values=preserve_values,
                ))
            except Exception as exc:  # noqa: BLE001
                failures.append({
                    'dataset': dataset,
                    'error': str(exc),
                    'preserve_top_k': preserve_values,
                    'stage': 'eval',
                })
                if args.fail_fast:
                    raise

    for preserve_top_k in preserve_values:
        try:
            matrices.append(compile_one_matrix(
                args,
                datasets=datasets,
                preserve_top_k=preserve_top_k,
            ))
        except Exception as exc:  # noqa: BLE001
            failures.append({
                'error': str(exc),
                'preserve_top_k': preserve_top_k,
                'stage': 'compile',
            })
            if args.fail_fast:
                raise

    sweep = [
        summarize_k(
            datasets=datasets,
            matrix=matrix,
            preserve_top_k=int(matrix['surface'].rsplit('k', 1)[1]),
        )
        for matrix in matrices
    ]
    output_json = args.output_json or args.output_root / 'm674_sweep_summary.json'
    output_md = args.output_md or args.output_root / 'm674_sweep_summary.md'
    payload = {
        'best_accepted': best_accepted(sweep),
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'eval_runs': eval_runs,
        'failures': failures,
        'output_json': str(output_json),
        'output_md': str(output_md),
        'preserve_top_k': preserve_values,
        'schema': 'm674_native_bm25_rescue_sweep_v1',
        'sweep': sweep,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_summary_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'best_accepted': payload.get('best_accepted'),
        'failures': payload['failures'],
        'summary': payload['output_json'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
