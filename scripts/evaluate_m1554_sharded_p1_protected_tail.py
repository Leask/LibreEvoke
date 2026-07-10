#!/usr/bin/env python3
"""Validate protected lexical admission over existing P1 generation shards."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import psycopg

from evaluate_ii42_beir15_native_baselines import query_bm25
from evaluate_p1_native_atoms_pg import (
    load_qrels,
    metrics_for_query,
    parse_query_atoms,
    query_generation_shards_index,
)
from ii42_plain_query import plain_text_to_raw_terms
from research_sae_m1546_exact_hybrid_capacity import fixed_union


SCHEMA = 'm1554_sharded_p1_protected_tail_v1'
POLICIES = ('p1_semantic', 'unified_append', 'unified_protected99')
QUALITY_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)
DEFAULT_DATASETS = ('climate-fever', 'dbpedia-entity', 'nq')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_beir15')
    parser.add_argument('--generation-table', default='ii42_p1.generations')
    parser.add_argument('--datasets', default=','.join(DEFAULT_DATASETS))
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=Path(
            '/Volumes/Betty/Tmp/m603_p1_product_atoms_official_beir15_v1'
        ),
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--semantic-candidate-k', type=int, default=256)
    parser.add_argument('--lexical-candidate-k', type=int, default=256)
    parser.add_argument('--lexical-reserve', type=int, default=16)
    parser.add_argument('--preserve-top-k', type=int, default=99)
    parser.add_argument('--limit-queries', type=int, default=100)
    parser.add_argument('--progress-every', type=int, default=25)
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def relation_suffix(dataset: str) -> str:
    return dataset.replace('-', '_')


def generation_ids(
    conn: psycopg.Connection[Any],
    *,
    generation_table: str,
    dataset: str,
) -> list[str]:
    prefix = f'{relation_suffix(dataset)}_p1_a000_native_shard_'
    rows = conn.execute(
        f'SELECT generation_id FROM {generation_table} '
        'WHERE generation_id LIKE %s ORDER BY generation_id',
        (prefix + '%',),
    ).fetchall()
    result = [str(row[0]) for row in rows]
    if not result:
        raise ValueError(f'{dataset}: no native generation shards')
    return result


def protected_order(
    candidates: Sequence[str],
    semantic: Sequence[str],
    lexical: Sequence[str],
    *,
    preserve_top_k: int,
) -> list[str]:
    head = list(semantic[:preserve_top_k])
    head_set = set(head)
    semantic_rank = {
        doc_id: rank for rank, doc_id in enumerate(semantic, start=1)
    }
    lexical_rank = {
        doc_id: rank for rank, doc_id in enumerate(lexical, start=1)
    }
    tail = [doc_id for doc_id in candidates if doc_id not in head_set]
    tail.sort(key=lambda doc_id: (
        lexical_rank.get(doc_id, 1_000_000_000),
        semantic_rank.get(doc_id, 1_000_000_000),
        doc_id,
    ))
    return head + tail


def overlap(left: Sequence[str], right: Sequence[str], k: int) -> float:
    return len(set(left[:k]) & set(right[:k])) / float(k)


def mean_rows(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    return {
        key: statistics.fmean(float(row[key]) for row in rows)
        for key in rows[0]
    }


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
) -> dict[str, Any]:
    started = time.monotonic()
    suffix = relation_suffix(dataset)
    doc_table = f'docs_{suffix}'
    shards = generation_ids(
        conn,
        generation_table=args.generation_table,
        dataset=dataset,
    )
    queries = parse_query_atoms(
        args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl',
        id_field='id',
    )
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]
    qrels = load_qrels(conn, schema=args.base_schema, dataset=dataset)
    query_rows = []
    total_k = args.semantic_candidate_k + args.lexical_reserve
    for query in queries:
        if query.query_id not in qrels:
            continue
        semantic_rows = query_generation_shards_index(
            conn,
            generation_ids=shards,
            generation_table=args.generation_table,
            k=args.semantic_candidate_k,
            query=query,
        )
        semantic = [doc_id for doc_id, _ in semantic_rows]
        lexical = query_bm25(
            conn,
            schema=args.base_schema,
            doc_table=doc_table,
            query_text=plain_text_to_raw_terms(query.text),
            k=args.lexical_candidate_k,
        )
        candidates = fixed_union(
            semantic,
            lexical,
            semantic_prefix=args.semantic_candidate_k,
            total_k=total_k,
        )
        protected = protected_order(
            candidates,
            semantic,
            lexical,
            preserve_top_k=args.preserve_top_k,
        )
        rankings = {
            'p1_semantic': semantic,
            'unified_append': candidates,
            'unified_protected99': protected,
        }
        variants = {}
        for policy, ranking in rankings.items():
            metrics = metrics_for_query(
                ranking,
                qrels[query.query_id],
                candidate_k=len(ranking),
            )
            metrics['dense_overlap_at_10'] = overlap(ranking, semantic, 10)
            metrics['dense_overlap_at_100'] = overlap(ranking, semantic, 100)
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
                f'[m1554] {dataset} {len(query_rows)}/{len(queries)} '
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
        'generation_ids': shards,
        'lexical_added_mean': statistics.fmean(
            float(row['lexical_added']) for row in query_rows
        ),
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
    candidate = macro['unified_protected99']
    delta = {key: candidate[key] - baseline[key] for key in QUALITY_KEYS}
    harms = []
    for dataset in datasets:
        base = dataset['variants']['p1_semantic']
        row = dataset['variants']['unified_protected99']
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
        '# M1554 Sharded P1 Protected Tail',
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
        'authorize_full_sharded_giant3'
        if gate['passed'] and args.limit_queries > 0
        else (
            'promote_sharded_giant3_evidence'
            if gate['passed']
            else 'stop_sharded_p1_protected_tail'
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
