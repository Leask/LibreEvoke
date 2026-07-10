#!/usr/bin/env python3
"""Evaluate additive BM25 rescue with a protected dense head."""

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
    fuse_candidates_native,
    macro_rows,
    record,
    summarize,
)
from ii42_plain_query import plain_text_to_raw_terms
from research_sae_m1546_exact_hybrid_capacity import fixed_union


SCHEMA = 'm1548_native_additive_tail_v1'
POLICIES = (
    'additive_append',
    'additive_head95_bm25',
    'additive_head95_rrf_p1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='ii42_beir15')
    parser.add_argument(
        '--datasets',
        default=(
            'nfcorpus,scifact,fiqa,arguana,scidocs,'
            'trec-covid,webis-touche2020'
        ),
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dense-k', type=int, default=256)
    parser.add_argument('--lexical-reserve', type=int, default=16)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=250)
    parser.add_argument('--include-query-rows', action='store_true')
    parser.add_argument('--selected-only', action='store_true')
    return parser.parse_args()


def head_protected_order(
    dense: Sequence[str],
    tail_order: Sequence[str],
    *,
    preserve_top_k: int,
) -> list[str]:
    preserved = list(dict.fromkeys(dense[:preserve_top_k]))
    seen = set(preserved)
    ordered = list(preserved)
    for document in tail_order:
        if document in seen:
            continue
        ordered.append(document)
        seen.add(document)
    return ordered


def bm25_tail_order(
    candidates: Sequence[str],
    dense: Sequence[str],
    bm25: Sequence[str],
    *,
    preserve_top_k: int,
) -> list[str]:
    preserved = set(dense[:preserve_top_k])
    dense_rank = {doc_id: rank for rank, doc_id in enumerate(dense, start=1)}
    bm25_rank = {doc_id: rank for rank, doc_id in enumerate(bm25, start=1)}
    tail = [doc_id for doc_id in candidates if doc_id not in preserved]
    tail.sort(
        key=lambda doc_id: (
            bm25_rank.get(doc_id, 1_000_000_000),
            dense_rank.get(doc_id, 1_000_000_000),
            doc_id,
        )
    )
    return list(dense[:preserve_top_k]) + tail


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    dataset: str,
    dense_k: int,
    lexical_reserve: int,
    preserve_top_k: int,
    rrf_k: float,
    limit_queries: int,
    progress_every: int,
    selected_only: bool,
) -> dict[str, Any]:
    info = fetch_dataset_info(conn, schema=schema, dataset=dataset)
    doc_table = str(info['table_name'])
    queries = load_queries(conn, schema=schema, dataset=dataset, limit=0)
    if limit_queries > 0:
        queries = queries[:limit_queries]
    qrels = load_qrels(conn, schema=schema, dataset=dataset)
    vector_probes = info['vector_probes']
    if vector_probes is not None:
        conn.execute(
            'SELECT set_config(%s, %s, false)',
            ('vchordrq.probes', str(vector_probes)),
        )
    enabled_policies = (
        POLICIES[:2] if selected_only else POLICIES
    )
    accumulators = {
        name: empty_accumulator()
        for name in ('dense', 'bm25', *enabled_policies)
    }
    total_k = dense_k + lexical_reserve
    query_rows = []
    started = time.monotonic()
    for offset, query in enumerate(queries, start=1):
        query_id = str(query['query_id'])
        if query_id not in qrels:
            continue
        query_qrels = qrels[query_id]
        step = time.monotonic()
        dense_ids = query_dense(
            conn,
            schema=schema,
            doc_table=doc_table,
            query_embedding=str(query['embedding']),
            k=dense_k,
        )
        dense_ms = (time.monotonic() - step) * 1000.0
        step = time.monotonic()
        bm25_ids = query_bm25(
            conn,
            schema=schema,
            doc_table=doc_table,
            query_text=plain_text_to_raw_terms(str(query['text'])),
            k=dense_k,
        )
        bm25_ms = (time.monotonic() - step) * 1000.0
        candidates = fixed_union(
            dense_ids,
            bm25_ids,
            semantic_prefix=dense_k,
            total_k=total_k,
        )
        rankings = {
            'additive_append': candidates,
            'additive_head95_bm25': bm25_tail_order(
                candidates,
                dense_ids,
                bm25_ids,
                preserve_top_k=preserve_top_k,
            ),
        }
        fuse_ms = 0.0
        if not selected_only:
            step = time.monotonic()
            rrf_ranking = fuse_candidates_native(
                conn,
                schema=schema,
                doc_table=doc_table,
                selected_ids=candidates,
                dense_ids=dense_ids,
                bm25_ids=bm25_ids,
                dense_weight=0.875,
                bm25_weight=0.125,
                total_k=total_k,
                rrf_k=rrf_k,
            )
            fuse_ms = (time.monotonic() - step) * 1000.0
            rankings['additive_head95_rrf_p1'] = head_protected_order(
                dense_ids,
                rrf_ranking,
                preserve_top_k=preserve_top_k,
            )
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
            qrels=query_qrels,
            latency_ms=dense_ms,
        )
        per_query['variants']['bm25'] = record(
            accumulators['bm25'],
            ranking=bm25_ids,
            candidates=bm25_ids,
            dense=dense_ids,
            qrels=query_qrels,
            latency_ms=bm25_ms,
        )
        for policy, ranking in rankings.items():
            per_query['variants'][policy] = record(
                accumulators[policy],
                ranking=ranking,
                candidates=candidates,
                dense=dense_ids,
                qrels=query_qrels,
                latency_ms=dense_ms + bm25_ms + fuse_ms,
            )
        query_rows.append(per_query)
        if progress_every > 0 and offset % progress_every == 0:
            print(
                f'[m1548] {dataset} {offset}/{len(queries)} '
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


def capacity_gate(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
) -> dict[str, Any]:
    rows = []
    row_safe = True
    wins = 0
    for dataset in datasets:
        dense_cub = dataset['variants']['dense']['quality'][
            'candidate_upper_bound'
        ]
        union_cub = dataset['variants']['additive_append']['quality'][
            'candidate_upper_bound'
        ]
        improvement = union_cub - dense_cub
        safe = improvement >= -1.0e-12
        row_safe &= safe
        wins += int(improvement > 0.0)
        rows.append(
            {
                'dataset': dataset['dataset'],
                'dense_cub': dense_cub,
                'union_cub': union_cub,
                'improvement': improvement,
                'row_safe': safe,
            }
        )
    macro_gain = (
        macro['additive_append']['quality']['candidate_upper_bound']
        - macro['dense']['quality']['candidate_upper_bound']
    )
    return {
        'capacity_authorized': row_safe and wins >= 2 and macro_gain >= 0.002,
        'macro_gain': macro_gain,
        'positive_rows': wins,
        'row_safe': row_safe,
        'datasets': rows,
    }


def retrieval_gate(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
) -> dict[str, Any]:
    policies = []
    dense_macro = macro['dense']['quality']
    for policy in (name for name in POLICIES if name in macro):
        candidate = macro[policy]['quality']
        delta = {
            key: candidate[key] - dense_macro[key]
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
            row = dataset['variants'][policy]['quality']
            harmful = [
                key
                for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10', 'recall_at_100')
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
        policies.append(
            {
                'policy': policy,
                'macro_delta': delta,
                'dataset_harms': dataset_harms,
                'pass': passed,
            }
        )
    passing = [row for row in policies if row['pass']]
    return {
        'retrieval_authorized': bool(passing),
        'selected_policy': passing[0]['policy'] if passing else None,
        'policies': policies,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    capacity = payload['capacity_gate']
    lines = [
        '# M1548 Native Additive Head-Protected Rescue',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"Capacity authorized: `{capacity['capacity_authorized']}`.",
        f"Macro CUB delta vs dense: `{capacity['macro_gain']:+.6f}`.",
        f"Retrieval authorized: `{payload['retrieval_gate']['retrieval_authorized']}`.",
        '',
        '| Dataset | Variant | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Candidates | Mean ms |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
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
                f"{row['candidate_count_mean']:.1f} | "
                f"{row['latency_ms_mean']:.3f} |"
            )
    lines.extend(['', '## Interpretation', '', payload['interpretation']])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    if (
        args.dense_k != 256
        or args.lexical_reserve != 16
        or args.preserve_top_k != 95
    ):
        raise ValueError('M1548 fixes dense256 + lexical16 with top95 protected')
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
                dense_k=args.dense_k,
                lexical_reserve=args.lexical_reserve,
                preserve_top_k=args.preserve_top_k,
                rrf_k=args.rrf_k,
                limit_queries=args.limit_queries,
                progress_every=args.progress_every,
                selected_only=args.selected_only,
            )
            for dataset in names
        ]
    macro = macro_rows(datasets)
    capacity = capacity_gate(datasets, macro)
    retrieval = retrieval_gate(datasets, macro)
    if capacity['capacity_authorized'] and retrieval['retrieval_authorized']:
        decision = 'promote_additive_head95_to_official15'
        interpretation = (
            'The additive union preserves dense capacity by construction, and '
            'a fixed head-protected policy converts part of that capacity into '
            'row-safe Recall/MAP. Expand the unchanged policy to official15.'
        )
    elif capacity['capacity_authorized']:
        decision = 'retain_additive_capacity_reject_tail_policy'
        interpretation = (
            'The additive union creates row-safe capacity, but neither the '
            'M674 BM25 tail transfer nor the protected P1-RRF tail converts it '
            'without row harm. Keep the source as a scorer-training substrate; '
            'do not promote either deterministic ranking policy.'
        )
    else:
        decision = 'stop_additive_exact_hybrid'
        interpretation = (
            'The additive candidate source did not produce enough CUB gain. '
            'Do not train a scorer.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'source_surface': (
            'official BEIR PostgreSQL tables; VectorChord ANN; II42 BM25; '
            'C-backed P1-RRF; M674 top95 transfer'
        ),
        'qrels_usage': 'evaluation_only_after_native_candidate_generation',
        'datasets': datasets,
        'macro': macro,
        'capacity_gate': capacity,
        'retrieval_gate': retrieval,
        'interpretation': interpretation,
    }
    if not args.include_query_rows:
        for dataset in payload['datasets']:
            dataset.pop('query_rows', None)
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    print(
        f"[m1548] decision={decision} "
        f"elapsed={payload['elapsed_seconds']:.1f}s",
        flush=True,
    )


if __name__ == '__main__':
    main()
