#!/usr/bin/env python3
"""Restrict P1 boundary admission to lexical-unique documents."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import psycopg

from evaluate_m1553_p1_single_index_protected_tail import (
    DEFAULT_DATASETS,
    QUALITY_KEYS,
    feature_args,
    fixed_union_rows,
    mean_rows,
    overlap,
    parse_csv,
    protected_order,
    ranked_source,
)
from evaluate_m673_native_bm25_rescue_pg import (
    query_native_hybrid_feature_rows,
)
from evaluate_p1_native_atoms_pg import (
    load_qrels,
    metrics_for_query,
    parse_query_atoms,
    prepare_hybrid_doc_ord_map,
)


SCHEMA = 'm1555_unique_lexical_boundary_v1'
POLICIES = (
    'p1_semantic',
    'unrestricted_protected99',
    'unique_lexical_protected99',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_beir15')
    parser.add_argument('--p1-schema', default='ii42_p1')
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=Path('runs/m603_p1_product_atoms_official_beir8_v1'),
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--semantic-candidate-k', type=int, default=256)
    parser.add_argument('--lexical-candidate-k', type=int, default=256)
    parser.add_argument('--lexical-reserve', type=int, default=16)
    parser.add_argument('--preserve-top-k', type=int, default=99)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=500)
    return parser.parse_args()


def unique_lexical_order(
    candidates: Sequence[dict[str, Any]],
    semantic: Sequence[dict[str, Any]],
    lexical: Sequence[dict[str, Any]],
    *,
    preserve_top_k: int,
) -> list[dict[str, Any]]:
    semantic_ids = {str(row['doc_id']) for row in semantic}
    candidate_ids = {str(row['doc_id']) for row in candidates}
    lexical_unique = [
        row
        for row in lexical
        if str(row['doc_id']) not in semantic_ids
        and str(row['doc_id']) in candidate_ids
    ]
    if not lexical_unique:
        return list(semantic)
    head = list(semantic[:preserve_top_k])
    tail = [*lexical_unique, *semantic[preserve_top_k:]]
    seen = {str(row['doc_id']) for row in head}
    deduplicated = []
    for row in tail:
        doc_id = str(row['doc_id'])
        if doc_id in seen:
            continue
        deduplicated.append(row)
        seen.add(doc_id)
    return head + deduplicated


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
) -> dict[str, Any]:
    started = time.monotonic()
    native_args = feature_args(args, dataset)
    queries = parse_query_atoms(
        args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl',
        id_field='id',
    )
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]
    qrels = load_qrels(conn, schema=args.base_schema, dataset=dataset)
    doc_ord_map = prepare_hybrid_doc_ord_map(conn, args=native_args)
    query_rows = []
    for query in queries:
        if query.query_id not in qrels:
            continue
        features = query_native_hybrid_feature_rows(
            conn,
            args=native_args,
            doc_ord_map_table=doc_ord_map,
            query=query,
        )
        semantic = ranked_source(
            features,
            rank_key='p1_rank',
            k=args.semantic_candidate_k,
        )
        lexical = ranked_source(
            features,
            rank_key='bm25_rank',
            k=args.lexical_candidate_k,
        )
        candidates = fixed_union_rows(
            semantic,
            lexical,
            lexical_reserve=args.lexical_reserve,
        )
        unrestricted = protected_order(
            candidates,
            semantic,
            preserve_top_k=args.preserve_top_k,
        )
        unique = unique_lexical_order(
            candidates,
            semantic,
            lexical,
            preserve_top_k=args.preserve_top_k,
        )
        rankings = {
            'p1_semantic': [str(row['doc_id']) for row in semantic],
            'unrestricted_protected99': [
                str(row['doc_id']) for row in unrestricted
            ],
            'unique_lexical_protected99': [
                str(row['doc_id']) for row in unique
            ],
        }
        variants = {}
        semantic_ranking = rankings['p1_semantic']
        for policy, ranking in rankings.items():
            metrics = metrics_for_query(
                ranking,
                qrels[query.query_id],
                candidate_k=len(ranking),
            )
            metrics['dense_overlap_at_10'] = overlap(
                ranking, semantic_ranking, 10
            )
            metrics['dense_overlap_at_100'] = overlap(
                ranking, semantic_ranking, 100
            )
            variants[policy] = metrics
        query_rows.append({
            'lexical_added': len(candidates) - len(semantic),
            'query_id': query.query_id,
            'variants': variants,
        })
        if (
            args.progress_every > 0
            and len(query_rows) % args.progress_every == 0
        ):
            print(
                f'[m1555] {dataset} {len(query_rows)}/{len(queries)} '
                f'elapsed_s={time.monotonic() - started:.1f}',
                flush=True,
            )
    variants = {
        policy: mean_rows([
            row['variants'][policy] for row in query_rows
        ])
        for policy in POLICIES
    }
    return {
        'dataset': dataset,
        'elapsed_seconds': time.monotonic() - started,
        'index_regclass': native_args.index_regclass,
        'query_count': len(query_rows),
        'query_rows': query_rows,
        'variants': variants,
    }


def macro_rows(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        policy: mean_rows([
            dataset['variants'][policy] for dataset in datasets
        ])
        for policy in POLICIES
    }


def gate_result(
    datasets: Sequence[dict[str, Any]],
    macro: dict[str, Any],
) -> dict[str, Any]:
    baseline = macro['p1_semantic']
    candidate = macro['unique_lexical_protected99']
    delta = {key: candidate[key] - baseline[key] for key in QUALITY_KEYS}
    harms = []
    for dataset in datasets:
        base = dataset['variants']['p1_semantic']
        row = dataset['variants']['unique_lexical_protected99']
        reasons = [
            key
            for key in ('map_at_100', 'ndcg_at_10', 'mrr_at_20', 'recall_at_100')
            if row[key] < base[key] - 1.0e-12
        ]
        if row['dense_overlap_at_10'] < 1.0 - 1.0e-12:
            reasons.append('semantic_top10')
        if reasons:
            harms.append({'dataset': dataset['dataset'], 'reasons': reasons})
    passed = (
        delta['candidate_upper_bound'] >= 0.002
        and delta['recall_at_100'] > 0.0
        and delta['map_at_100'] >= -1.0e-12
        and delta['ndcg_at_10'] >= -1.0e-12
        and delta['mrr_at_20'] >= -1.0e-12
        and not harms
    )
    return {'dataset_harms': harms, 'macro_delta': delta, 'passed': passed}


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M1555 Unique Lexical Boundary',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Dataset | Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB | '
        'O@10 | O@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        for policy in POLICIES:
            row = dataset['variants'][policy]
            lines.append(
                f"| {dataset['dataset']} | {policy} | "
                f"{row['ndcg_at_10']:.6f} | {row['map_at_100']:.6f} | "
                f"{row['recall_at_100']:.6f} | {row['mrr_at_20']:.6f} | "
                f"{row['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} |"
            )
    lines.extend([
        '',
        '## Gate',
        '',
        f"- Passed: `{payload['gate']['passed']}`",
        f"- Macro delta: `{payload['gate']['macro_delta']}`",
        f"- Dataset harms: `{payload['gate']['dataset_harms']}`",
    ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    started = time.monotonic()
    datasets = []
    with psycopg.connect(args.dsn) as conn:
        conn.prepare_threshold = None
        conn.execute('SELECT set_config(%s, %s, false)', ('statement_timeout', '0'))
        for dataset in parse_csv(args.datasets):
            datasets.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
            ))
    macro = macro_rows(datasets)
    gate = gate_result(datasets, macro)
    decision = (
        'promote_unique_lexical_boundary'
        if gate['passed']
        else 'stop_unique_lexical_boundary'
    )
    payload = {
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'datasets': datasets,
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'gate': gate,
        'macro': macro,
        'qrels_usage': 'evaluation_only',
        'schema': SCHEMA,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render_markdown(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'decision': decision,
        'elapsed_seconds': payload['elapsed_seconds'],
        'gate': gate,
        'macro': macro,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
