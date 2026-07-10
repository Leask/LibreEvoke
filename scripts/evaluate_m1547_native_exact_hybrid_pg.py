#!/usr/bin/env python3
"""Evaluate the M1546 fixed dense/BM25 union through native PostgreSQL."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_ii42_beir15_native_baselines import (
    fetch_dataset_info,
    load_qrels,
    load_queries,
    metrics_for_query,
    qident,
    query_bm25,
    query_dense,
)
from ii42_plain_query import plain_text_to_raw_terms
from research_sae_m1541_pooled_dense_posting_capacity import overlap
from research_sae_m1546_exact_hybrid_capacity import POLICIES, fixed_union


SCHEMA = 'm1547_native_exact_hybrid_v1'
METRICS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='ii42_beir15')
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--total-k', type=int, default=256)
    parser.add_argument('--semantic-prefix', type=int, default=240)
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=100)
    parser.add_argument('--clearml-project', default='II42/M1547')
    parser.add_argument('--clearml-task', default='m1547-native-exact-hybrid')
    parser.add_argument('--disable-clearml', action='store_true')
    return parser.parse_args()


def fuse_candidates_native(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    doc_table: str,
    selected_ids: Sequence[str],
    dense_ids: Sequence[str],
    bm25_ids: Sequence[str],
    dense_weight: float,
    bm25_weight: float,
    total_k: int,
    rrf_k: float,
) -> list[str]:
    dense_ranks = list(range(1, len(dense_ids) + 1))
    bm25_ranks = list(range(1, len(bm25_ids) + 1))
    rows = conn.execute(
        sql.SQL("""
            WITH selected(doc_id) AS (
                SELECT * FROM unnest(%s::text[])
            ),
            dense_input(doc_id, source_rank) AS (
                SELECT * FROM unnest(%s::text[], %s::int4[])
            ),
            bm25_input(doc_id, source_rank) AS (
                SELECT * FROM unnest(%s::text[], %s::int4[])
            ),
            dense_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'dense',
                    d.ctid,
                    (1.0 / di.source_rank)::real,
                    di.source_rank,
                    %s::real,
                    'identity',
                    'higher_is_better'
                ) AS c
                FROM dense_input di
                JOIN selected s USING (doc_id)
                JOIN {}.{} d USING (doc_id)
            ),
            bm25_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'bm25',
                    d.ctid,
                    (1.0 / bi.source_rank)::real,
                    bi.source_rank,
                    %s::real,
                    'identity',
                    'higher_is_better'
                ) AS c
                FROM bm25_input bi
                JOIN selected s USING (doc_id)
                JOIN {}.{} d USING (doc_id)
            ),
            fused AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM dense_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    'rrf',
                    %s::real
                )
            )
            SELECT d.doc_id
            FROM fused f
            JOIN {}.{} d ON d.ctid = f.ctid
            ORDER BY f.score DESC, d.doc_id
        """).format(
            qident(schema),
            qident(doc_table),
            qident(schema),
            qident(doc_table),
            qident(schema),
            qident(doc_table),
        ),
        (
            list(selected_ids),
            list(dense_ids),
            dense_ranks,
            list(bm25_ids),
            bm25_ranks,
            dense_weight,
            bm25_weight,
            total_k,
            rrf_k,
        ),
    ).fetchall()
    return [str(row[0]) for row in rows]


def candidate_upper_bound(
    candidates: Sequence[str],
    qrels: Mapping[str, float],
) -> float:
    if not qrels:
        return 0.0
    return len(set(candidates) & set(qrels)) / len(qrels)


def empty_accumulator() -> dict[str, list[Any]]:
    return {
        'metrics': [],
        'candidate_count': [],
        'dense_overlap_at_10': [],
        'dense_overlap_at_100': [],
        'latency_ms': [],
    }


def record(
    accumulator: dict[str, list[Any]],
    *,
    ranking: Sequence[str],
    candidates: Sequence[str],
    dense: Sequence[str],
    qrels: dict[str, float],
    latency_ms: float,
) -> dict[str, Any]:
    metrics = metrics_for_query(
        list(ranking),
        qrels,
        candidate_k=len(candidates),
    )
    metrics['candidate_upper_bound'] = candidate_upper_bound(candidates, qrels)
    row = {
        'metrics': metrics,
        'candidate_count': len(candidates),
        'dense_overlap_at_10': overlap(ranking, dense, 10),
        'dense_overlap_at_100': overlap(ranking, dense, 100),
        'latency_ms': latency_ms,
    }
    for key, value in row.items():
        accumulator[key].append(value)
    return row


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    offset = min(len(ordered) - 1, int(fraction * len(ordered)))
    return float(ordered[offset])


def summarize(accumulator: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    metrics = accumulator['metrics']
    return {
        'quality': {
            key: statistics.fmean(float(row[key]) for row in metrics)
            for key in METRICS
        },
        'candidate_count_mean': statistics.fmean(
            float(value) for value in accumulator['candidate_count']
        ),
        'dense_overlap_at_10': statistics.fmean(
            float(value) for value in accumulator['dense_overlap_at_10']
        ),
        'dense_overlap_at_100': statistics.fmean(
            float(value) for value in accumulator['dense_overlap_at_100']
        ),
        'latency_ms_mean': statistics.fmean(
            float(value) for value in accumulator['latency_ms']
        ),
        'latency_ms_p95': percentile(
            [float(value) for value in accumulator['latency_ms']],
            0.95,
        ),
    }


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    dataset: str,
    total_k: int,
    semantic_prefix: int,
    rrf_k: float,
    limit_queries: int,
    progress_every: int,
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
    accumulators = {
        name: empty_accumulator()
        for name in ('dense', 'bm25', *POLICIES)
    }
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
            k=total_k,
        )
        dense_ms = (time.monotonic() - step) * 1000.0
        step = time.monotonic()
        bm25_ids = query_bm25(
            conn,
            schema=schema,
            doc_table=doc_table,
            query_text=plain_text_to_raw_terms(str(query['text'])),
            k=total_k,
        )
        bm25_ms = (time.monotonic() - step) * 1000.0
        selected = fixed_union(
            dense_ids,
            bm25_ids,
            semantic_prefix=semantic_prefix,
            total_k=total_k,
        )
        per_query = {
            'query_id': query_id,
            'lexical_added': max(0, len(selected) - semantic_prefix),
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
        for policy, (dense_weight, bm25_weight) in POLICIES.items():
            step = time.monotonic()
            ranking = fuse_candidates_native(
                conn,
                schema=schema,
                doc_table=doc_table,
                selected_ids=selected,
                dense_ids=dense_ids,
                bm25_ids=bm25_ids,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                total_k=total_k,
                rrf_k=rrf_k,
            )
            fuse_ms = (time.monotonic() - step) * 1000.0
            per_query['variants'][policy] = record(
                accumulators[policy],
                ranking=ranking,
                candidates=selected,
                dense=dense_ids,
                qrels=query_qrels,
                latency_ms=dense_ms + bm25_ms + fuse_ms,
            )
        query_rows.append(per_query)
        if progress_every > 0 and offset % progress_every == 0:
            print(
                f'[m1547] {dataset} {offset}/{len(queries)} '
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


def macro_rows(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for name in datasets[0]['variants']:
        rows = [dataset['variants'][name] for dataset in datasets]
        output[name] = {
            'quality': {
                key: statistics.fmean(row['quality'][key] for row in rows)
                for key in METRICS
            },
            'candidate_count_mean': statistics.fmean(
                row['candidate_count_mean'] for row in rows
            ),
            'dense_overlap_at_10': statistics.fmean(
                row['dense_overlap_at_10'] for row in rows
            ),
            'dense_overlap_at_100': statistics.fmean(
                row['dense_overlap_at_100'] for row in rows
            ),
            'latency_ms_mean': statistics.fmean(
                row['latency_ms_mean'] for row in rows
            ),
            'latency_ms_p95': statistics.fmean(
                row['latency_ms_p95'] for row in rows
            ),
        }
    return output


def capacity_gate(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
) -> dict[str, Any]:
    rows = []
    row_safe = True
    non_ceiling_wins = 0
    for dataset in datasets:
        dense_cub = dataset['variants']['dense']['quality'][
            'candidate_upper_bound'
        ]
        bm25_cub = dataset['variants']['bm25']['quality'][
            'candidate_upper_bound'
        ]
        union_cub = dataset['variants']['rrf_p1_a0125']['quality'][
            'candidate_upper_bound'
        ]
        baseline = max(dense_cub, bm25_cub)
        improvement = union_cub - baseline
        safe = improvement >= -0.005
        ceiling = baseline >= 0.98
        win = not ceiling and improvement >= 0.005
        row_safe &= safe
        non_ceiling_wins += int(win)
        rows.append(
            {
                'dataset': dataset['dataset'],
                'baseline_cub': baseline,
                'union_cub': union_cub,
                'improvement': improvement,
                'ceiling_row': ceiling,
                'row_safe': safe,
                'non_ceiling_win': win,
            }
        )
    baseline_macro = max(
        macro['dense']['quality']['candidate_upper_bound'],
        macro['bm25']['quality']['candidate_upper_bound'],
    )
    union_macro = macro['rrf_p1_a0125']['quality']['candidate_upper_bound']
    macro_gain = union_macro - baseline_macro
    return {
        'capacity_authorized': (
            row_safe and non_ceiling_wins >= 1 and macro_gain >= 0.002
        ),
        'macro_baseline_cub': baseline_macro,
        'macro_union_cub': union_macro,
        'macro_gain': macro_gain,
        'non_ceiling_wins': non_ceiling_wins,
        'row_safe': row_safe,
        'datasets': rows,
    }


def retrieval_gate(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
) -> dict[str, Any]:
    policies = []
    for policy in POLICIES:
        fusion = macro[policy]['quality']
        dense = macro['dense']['quality']
        bm25 = macro['bm25']['quality']
        best = {
            key: max(dense[key], bm25[key])
            for key in ('ndcg_at_10', 'map_at_100', 'recall_at_100', 'mrr_at_20')
        }
        checks = {
            'recall_improves': fusion['recall_at_100'] > best['recall_at_100'],
            'map_improves': fusion['map_at_100'] > best['map_at_100'],
            'ndcg_floor': fusion['ndcg_at_10'] >= 0.98 * best['ndcg_at_10'],
            'mrr_floor': fusion['mrr_at_20'] >= 0.98 * best['mrr_at_20'],
        }
        row_safe = True
        for dataset in datasets:
            fusion_row = dataset['variants'][policy]['quality']
            dense_row = dataset['variants']['dense']['quality']
            bm25_row = dataset['variants']['bm25']['quality']
            row_safe &= (
                fusion_row['recall_at_100']
                >= 0.90
                * max(dense_row['recall_at_100'], bm25_row['recall_at_100'])
                and fusion_row['ndcg_at_10']
                >= 0.90
                * max(dense_row['ndcg_at_10'], bm25_row['ndcg_at_10'])
            )
        policies.append(
            {
                'policy': policy,
                **checks,
                'all_rows_safe': row_safe,
                'pass': all(checks.values()) and row_safe,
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
        '# M1547 Native Exact Dense/BM25 Hybrid',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"Capacity authorized: `{capacity['capacity_authorized']}`.",
        f"Macro CUB delta: `{capacity['macro_gain']:+.6f}`.",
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


def init_clearml(args: argparse.Namespace) -> Any | None:
    if args.disable_clearml:
        return None
    try:
        from clearml import Task
    except ImportError:
        return None
    try:
        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
    except Exception as exc:
        print(f'[m1547] ClearML disabled: {exc}', file=sys.stderr, flush=True)
        return None
    parameters = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    task.connect(parameters, name='m1547')
    return task


def main() -> None:
    args = parse_args()
    if args.total_k != 256 or args.semantic_prefix != 240:
        raise ValueError('M1547 fixes the M1546 policy at dense240/total256')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task = init_clearml(args)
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
                total_k=args.total_k,
                semantic_prefix=args.semantic_prefix,
                rrf_k=args.rrf_k,
                limit_queries=args.limit_queries,
                progress_every=args.progress_every,
            )
            for dataset in names
        ]
    macro = macro_rows(datasets)
    capacity = capacity_gate(datasets, macro)
    retrieval = retrieval_gate(datasets, macro)
    if capacity['capacity_authorized'] and retrieval['retrieval_authorized']:
        decision = 'promote_native_rrf_to_broader_validation'
        interpretation = (
            'The fixed native union adds row-safe capacity and the C-backed '
            'RRF policy uses it safely. Expand the unchanged policy to the '
            'remaining official BEIR rows.'
        )
    elif capacity['capacity_authorized']:
        decision = 'promote_native_union_to_broader_validation'
        interpretation = (
            'The fixed native union adds row-safe capacity, but neither '
            'predeclared RRF policy preserves all ranking metrics. Expand the '
            'candidate-capacity audit before authorizing one constrained '
            'global scorer.'
        )
    else:
        decision = 'stop_native_exact_hybrid'
        interpretation = (
            'The fixed candidate-capacity gain does not survive the official '
            'native VectorChord/BM25 surface. Do not train a scorer.'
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
            'C-backed ii42_hybrid_fuse_candidates'
        ),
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
    if task is not None:
        task.upload_artifact('m1547-summary', artifact_object=str(json_path))
        task.close()
    print(
        f"[m1547] decision={decision} "
        f"elapsed={payload['elapsed_seconds']:.1f}s",
        flush=True,
    )


if __name__ == '__main__':
    main()
