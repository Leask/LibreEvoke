#!/usr/bin/env python3
"""Validate the M674 top99 safety endpoint on the M1548 additive union."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import psycopg

from evaluate_ii42_beir15_native_baselines import (
    fetch_dataset_info,
    load_qrels,
    load_queries,
    query_bm25,
    query_dense,
)
from evaluate_m1547_native_exact_hybrid_pg import (
    empty_accumulator,
    record,
    summarize,
)
from evaluate_m1548_native_additive_tail_pg import (
    bm25_tail_order,
    capacity_gate,
    macro_rows,
)
from ii42_plain_query import plain_text_to_raw_terms
from research_sae_m1546_exact_hybrid_capacity import fixed_union


SCHEMA = 'm1549_native_additive_top99_v1'
POLICY = 'additive_head99_bm25'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='ii42_beir15')
    parser.add_argument('--datasets', default='climate-fever,dbpedia-entity')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=250)
    return parser.parse_args()


def rename_policy(dataset: dict[str, Any]) -> dict[str, Any]:
    variants = dataset['variants']
    variants[POLICY] = variants.pop('additive_head95_bm25')
    return dataset


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    dataset: str,
    dense_k: int,
    lexical_reserve: int,
    preserve_top_k: int,
    limit_queries: int,
    progress_every: int,
) -> dict[str, Any]:
    """Evaluate exact M1549 policy without alternating large index families."""
    info = fetch_dataset_info(conn, schema=schema, dataset=dataset)
    doc_table = str(info['table_name'])
    queries = load_queries(conn, schema=schema, dataset=dataset, limit=0)
    if limit_queries > 0:
        queries = queries[:limit_queries]
    qrels = load_qrels(conn, schema=schema, dataset=dataset)
    queries = [query for query in queries if str(query['query_id']) in qrels]
    vector_probes = info['vector_probes']
    if vector_probes is not None:
        conn.execute(
            'SELECT set_config(%s, %s, false)',
            ('vchordrq.probes', str(vector_probes)),
        )

    started = time.monotonic()
    bm25_rows = []
    for offset, query in enumerate(queries, start=1):
        step = time.monotonic()
        ranking = query_bm25(
            conn,
            schema=schema,
            doc_table=doc_table,
            query_text=plain_text_to_raw_terms(str(query['text'])),
            k=dense_k,
        )
        bm25_rows.append((ranking, (time.monotonic() - step) * 1000.0))
        if progress_every > 0 and offset % progress_every == 0:
            print(
                f'[m1549] {dataset} bm25 {offset}/{len(queries)} '
                f'elapsed_s={time.monotonic() - started:.1f}',
                flush=True,
            )

    accumulators = {
        name: empty_accumulator()
        for name in ('dense', 'bm25', 'additive_append', POLICY)
    }
    total_k = dense_k + lexical_reserve
    query_rows = []
    for offset, (query, bm25_row) in enumerate(
        zip(queries, bm25_rows, strict=True),
        start=1,
    ):
        query_id = str(query['query_id'])
        bm25_ids, bm25_ms = bm25_row
        step = time.monotonic()
        dense_ids = query_dense(
            conn,
            schema=schema,
            doc_table=doc_table,
            query_embedding=str(query['embedding']),
            k=dense_k,
        )
        dense_ms = (time.monotonic() - step) * 1000.0
        candidates = fixed_union(
            dense_ids,
            bm25_ids,
            semantic_prefix=dense_k,
            total_k=total_k,
        )
        rankings = {
            'additive_append': candidates,
            POLICY: bm25_tail_order(
                candidates,
                dense_ids,
                bm25_ids,
                preserve_top_k=preserve_top_k,
            ),
        }
        per_query = {
            'query_id': query_id,
            'lexical_added': max(0, len(candidates) - len(dense_ids)),
            'variants': {},
        }
        per_query['variants']['dense'] = record(
            accumulators['dense'],
            ranking=dense_ids,
            candidates=dense_ids,
            dense=dense_ids,
            qrels=qrels[query_id],
            latency_ms=dense_ms,
        )
        per_query['variants']['bm25'] = record(
            accumulators['bm25'],
            ranking=bm25_ids,
            candidates=bm25_ids,
            dense=dense_ids,
            qrels=qrels[query_id],
            latency_ms=bm25_ms,
        )
        for policy, ranking in rankings.items():
            per_query['variants'][policy] = record(
                accumulators[policy],
                ranking=ranking,
                candidates=candidates,
                dense=dense_ids,
                qrels=qrels[query_id],
                latency_ms=dense_ms + bm25_ms,
            )
        query_rows.append(per_query)
        if progress_every > 0 and offset % progress_every == 0:
            print(
                f'[m1549] {dataset} dense {offset}/{len(queries)} '
                f'elapsed_s={time.monotonic() - started:.1f}',
                flush=True,
            )
    return {
        'dataset': dataset,
        'doc_table': doc_table,
        'queries': len(query_rows),
        'vector_probes': vector_probes,
        'elapsed_seconds': time.monotonic() - started,
        'variants': {
            name: summarize(accumulator)
            for name, accumulator in accumulators.items()
        },
        'lexical_added_mean': statistics.fmean(
            float(row['lexical_added']) for row in query_rows
        ),
        'query_rows': query_rows,
    }


def retrieval_gate(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
) -> dict[str, Any]:
    dense = macro['dense']['quality']
    candidate = macro[POLICY]['quality']
    delta = {
        key: candidate[key] - dense[key]
        for key in (
            'candidate_upper_bound',
            'map_at_100',
            'mrr_at_20',
            'ndcg_at_10',
            'recall_at_100',
        )
    }
    dataset_harms = []
    for dataset in datasets:
        baseline = dataset['variants']['dense']['quality']
        row = dataset['variants'][POLICY]['quality']
        harmful = [
            key
            for key in (
                'map_at_100',
                'mrr_at_20',
                'ndcg_at_10',
                'recall_at_100',
            )
            if row[key] < baseline[key] - 1.0e-12
        ]
        if harmful:
            dataset_harms.append(
                {'dataset': dataset['dataset'], 'metrics': harmful}
            )
    passed = (
        delta['candidate_upper_bound'] >= 0.002
        and delta['recall_at_100'] > 0.0
        and delta['map_at_100'] >= 0.0
        and delta['ndcg_at_10'] >= -1.0e-12
        and delta['mrr_at_20'] >= -1.0e-12
        and not dataset_harms
    )
    return {
        'retrieval_authorized': passed,
        'selected_policy': POLICY if passed else None,
        'macro_delta': delta,
        'dataset_harms': dataset_harms,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    capacity = payload['capacity_gate']
    lines = [
        '# M1549 Native Additive Top99 Safety Endpoint',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"Capacity authorized: `{capacity['capacity_authorized']}`.",
        f"Macro CUB delta vs dense: `{capacity['macro_gain']:+.6f}`.",
        f"Retrieval authorized: `{payload['retrieval_gate']['retrieval_authorized']}`.",
        '',
        '| Dataset | Variant | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Mean ms |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        for name, row in dataset['variants'].items():
            quality = row['quality']
            lines.append(
                f"| {dataset['dataset']} | {name} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['latency_ms_mean']:.3f} |"
            )
    lines.extend(['', '## Interpretation', '', payload['interpretation']])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    names = [value.strip() for value in args.datasets.split(',') if value.strip()]
    with psycopg.connect(args.dsn) as conn:
        conn.prepare_threshold = None
        conn.execute('SELECT set_config(%s, %s, false)', ('statement_timeout', '0'))
        conn.execute(
            'SELECT set_config(%s, %s, false)',
            ('plan_cache_mode', 'force_custom_plan'),
        )
        datasets = [
            evaluate_dataset(
                conn,
                schema=args.schema,
                dataset=dataset,
                dense_k=256,
                lexical_reserve=16,
                preserve_top_k=99,
                limit_queries=args.limit_queries,
                progress_every=args.progress_every,
            )
            for dataset in names
        ]
    macro = macro_rows(datasets)
    capacity = capacity_gate(datasets, macro)
    retrieval = retrieval_gate(datasets, macro)
    if capacity['capacity_authorized'] and retrieval['retrieval_authorized']:
        decision = 'promote_additive_top99_to_official15'
        interpretation = (
            'The M674 top99 safety endpoint removes M1548 top95 row harm while '
            'retaining additive CUB, Recall, and MAP gains. Validate this '
            'unchanged endpoint on all official rows.'
        )
    elif capacity['capacity_authorized']:
        decision = 'retain_additive_capacity_reject_deterministic_tail'
        interpretation = (
            'Additive candidate capacity remains valid, but the conservative '
            'top99 deterministic rescue still causes row harm or no retrieval '
            'gain. Stop deterministic preserve-k tuning.'
        )
    else:
        decision = 'stop_additive_exact_hybrid'
        interpretation = 'The additive source fails the native capacity gate.'
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only_after_native_candidate_generation',
        'datasets': datasets,
        'macro': macro,
        'capacity_gate': capacity,
        'retrieval_gate': retrieval,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    print(
        f"[m1549] decision={decision} "
        f"elapsed={payload['elapsed_seconds']:.1f}s",
        flush=True,
    )


if __name__ == '__main__':
    main()
