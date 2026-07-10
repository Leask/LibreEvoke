#!/usr/bin/env python3
"""Evaluate P1 semantic and lexical postings through one native index."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import psycopg

from evaluate_m673_native_bm25_rescue_pg import (
    query_native_hybrid_feature_rows,
)
from evaluate_p1_native_atoms_pg import (
    load_qrels,
    metrics_for_query,
    parse_query_atoms,
    prepare_hybrid_doc_ord_map,
)


SCHEMA = 'm1553_p1_single_index_protected_tail_v1'
POLICIES = (
    'p1_semantic',
    'same_index_lexical',
    'unified_append',
    'unified_protected99',
)
QUALITY_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)
DEFAULT_DATASETS = (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_shared15')
    parser.add_argument('--p1-schema', default='ii42_p1_shared15')
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=Path('runs/m603_p1_product_atoms_shared15_v1'),
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--semantic-candidate-k', type=int, default=256)
    parser.add_argument('--lexical-candidate-k', type=int, default=256)
    parser.add_argument('--lexical-reserve', type=int, default=16)
    parser.add_argument('--preserve-top-k', type=int, default=99)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=50)
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def relation_suffix(dataset: str) -> str:
    return dataset.replace('-', '_')


def feature_args(args: argparse.Namespace, dataset: str) -> argparse.Namespace:
    suffix = relation_suffix(dataset)
    index_regclass = f'{args.base_schema}.docs_{suffix}_p1_a0125_idx'
    return argparse.Namespace(
        base_schema=args.base_schema,
        bm25_candidate_k=args.lexical_candidate_k,
        bm25_index_regclass=index_regclass,
        bm25_normalizer='zscore',
        bm25_weight=1.0,
        dataset=dataset,
        doc_atom_table=(
            f'{args.p1_schema}.{suffix}_p1_a0125_atoms'
        ),
        docs_table=f'{args.base_schema}.docs_{suffix}',
        fusion='score',
        index_regclass=index_regclass,
        k=args.semantic_candidate_k + args.lexical_candidate_k,
        rrf_k=60.0,
        semantic_candidate_k=args.semantic_candidate_k,
        semantic_normalizer='zscore',
        semantic_weight=1.0,
    )


def ranked_source(
    rows: Sequence[dict[str, Any]],
    *,
    rank_key: str,
    k: int,
) -> list[dict[str, Any]]:
    available = [row for row in rows if row.get(rank_key) is not None]
    available.sort(key=lambda row: (
        int(row[rank_key]),
        str(row['doc_id']),
    ))
    return available[:k]


def fixed_union_rows(
    semantic: Sequence[dict[str, Any]],
    lexical: Sequence[dict[str, Any]],
    *,
    lexical_reserve: int,
) -> list[dict[str, Any]]:
    selected = list(semantic)
    seen = {str(row['doc_id']) for row in selected}
    total_k = len(semantic) + lexical_reserve
    for row in lexical:
        doc_id = str(row['doc_id'])
        if doc_id in seen:
            continue
        selected.append(row)
        seen.add(doc_id)
        if len(selected) >= total_k:
            break
    return selected


def protected_order(
    candidates: Sequence[dict[str, Any]],
    semantic: Sequence[dict[str, Any]],
    *,
    preserve_top_k: int,
) -> list[dict[str, Any]]:
    head = list(semantic[:preserve_top_k])
    head_ids = {str(row['doc_id']) for row in head}
    tail = [row for row in candidates if str(row['doc_id']) not in head_ids]
    tail.sort(key=lambda row: (
        int(row.get('bm25_rank') or 1_000_000_000),
        int(row.get('p1_rank') or 1_000_000_000),
        str(row['doc_id']),
    ))
    return head + tail


def overlap(left: Sequence[str], right: Sequence[str], k: int) -> float:
    return len(set(left[:k]) & set(right[:k])) / float(k)


def mean_rows(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    return {
        key: statistics.fmean(float(row[key]) for row in rows)
        for key in rows[0]
    }


def summarize_query_rows(
    query_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    variants = {}
    for policy in POLICIES:
        rows = [row['variants'][policy] for row in query_rows]
        variants[policy] = mean_rows(rows)
    return {'query_count': len(query_rows), 'variants': variants}


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
) -> dict[str, Any]:
    started = time.monotonic()
    native_args = feature_args(args, dataset)
    query_path = (
        args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
    )
    queries = parse_query_atoms(query_path, id_field='id')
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
        protected = protected_order(
            candidates,
            semantic,
            preserve_top_k=args.preserve_top_k,
        )
        rankings = {
            'p1_semantic': [str(row['doc_id']) for row in semantic],
            'same_index_lexical': [str(row['doc_id']) for row in lexical],
            'unified_append': [str(row['doc_id']) for row in candidates],
            'unified_protected99': [str(row['doc_id']) for row in protected],
        }
        semantic_ranking = rankings['p1_semantic']
        variants = {}
        for policy, ranking in rankings.items():
            metrics = metrics_for_query(
                ranking,
                qrels[query.query_id],
                candidate_k=len(ranking),
            )
            metrics['dense_overlap_at_10'] = overlap(
                ranking,
                semantic_ranking,
                10,
            )
            metrics['dense_overlap_at_100'] = overlap(
                ranking,
                semantic_ranking,
                100,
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
                f'[m1553] {dataset} {len(query_rows)}/{len(queries)} '
                f'elapsed_s={time.monotonic() - started:.1f}',
                flush=True,
            )
    summary = summarize_query_rows(query_rows)
    return {
        'dataset': dataset,
        'elapsed_seconds': time.monotonic() - started,
        'index_regclass': native_args.index_regclass,
        'lexical_added_mean': statistics.fmean(
            float(row['lexical_added']) for row in query_rows
        ),
        'query_count': len(query_rows),
        'query_rows': query_rows,
        'variants': summary['variants'],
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
    candidate = macro['unified_protected99']
    macro_delta = {
        key: candidate[key] - baseline[key] for key in QUALITY_KEYS
    }
    harms = []
    for dataset in datasets:
        base = dataset['variants']['p1_semantic']
        row = dataset['variants']['unified_protected99']
        reasons = []
        for key in ('map_at_100', 'ndcg_at_10', 'mrr_at_20', 'recall_at_100'):
            if row[key] < base[key] - 1.0e-12:
                reasons.append(key)
        if row['dense_overlap_at_10'] < 1.0 - 1.0e-12:
            reasons.append('semantic_top10')
        if reasons:
            harms.append({'dataset': dataset['dataset'], 'reasons': reasons})
    passed = (
        macro_delta['candidate_upper_bound'] >= 0.002
        and macro_delta['recall_at_100'] > 0.0
        and macro_delta['map_at_100'] >= -1.0e-12
        and macro_delta['ndcg_at_10'] >= -1.0e-12
        and macro_delta['mrr_at_20'] >= -1.0e-12
        and not harms
    )
    return {
        'dataset_harms': harms,
        'macro_delta': macro_delta,
        'passed': passed,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M1553 P1 Single-Index Protected Tail',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        'Semantic and lexical candidates use the same model-backed P1 index '
        'regclass on every row.',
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
    if args.preserve_top_k >= args.semantic_candidate_k:
        raise ValueError('preserve top-k must be below semantic candidate k')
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
        'authorize_full_shared15_single_index'
        if gate['passed'] and len(datasets) < len(DEFAULT_DATASETS)
        else (
            'promote_p1_single_index_protected_tail'
            if gate['passed']
            else 'stop_p1_single_index_protected_tail'
        )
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
