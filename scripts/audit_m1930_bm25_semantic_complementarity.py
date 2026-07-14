#!/usr/bin/env python3
"""Audit native BM25-miss recovery by frozen semantic posting parents."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA = 'm1930_bm25_semantic_complementarity_v1'
ROUTES = ('p1', 'm1914', 'opensearch')
TRAINABLE_ROUTES = ('m1914', 'opensearch')
DEPTHS = (100, 1000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic-root', type=Path, required=True)
    parser.add_argument('--bm25-root', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='fiqa,arguana,nfcorpus,scifact',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_beir15')
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_semantic_trace(
    path: Path,
) -> dict[str, dict[str, tuple[float, int | None]]]:
    output = {}
    for row in read_jsonl(path):
        query_id = str(row['query_id'])
        relevant = {}
        for item in row['relevant_docs']:
            rank = item['rank']
            relevant[str(item['doc_id'])] = (
                float(item['grade']),
                int(rank) if rank is not None else None,
            )
        output[query_id] = relevant
    return output


def load_ranking_positions(path: Path) -> dict[str, dict[str, int]]:
    output = {}
    for row in read_jsonl(path):
        query_id = str(row.get('query_id') or row.get('id'))
        values = row.get('doc_ids')
        if values is None:
            values = row.get('ranking')
        if not isinstance(values, list):
            raise ValueError(f'ranking row lacks doc_ids: {query_id}')
        doc_ids = []
        for item in values:
            if isinstance(item, str):
                doc_ids.append(item)
            elif isinstance(item, Mapping):
                doc_ids.append(str(item.get('doc_id') or item.get('id')))
            else:
                raise ValueError(f'invalid ranking item: {query_id}')
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError(f'duplicate ranking documents: {query_id}')
        output[query_id] = {
            doc_id: rank
            for rank, doc_id in enumerate(doc_ids, start=1)
        }
    return output


def hit(rank: int | None, depth: int) -> bool:
    return rank is not None and rank <= depth


def category(bm25_hit: bool, semantic_hit: bool) -> str:
    if bm25_hit and semantic_hit:
        return 'both'
    if bm25_hit:
        return 'bm25_only'
    if semantic_hit:
        return 'semantic_only'
    return 'neither'


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def semantic_native_cost(summary_path: Path) -> dict[str, Any]:
    payload = json.loads(summary_path.read_text(encoding='utf-8'))
    storage = payload['native_storage']
    summary = payload['summary']
    return {
        'storage_bytes': int(storage['total_bytes']),
        'latency_mean_ms': float(summary['query_latency_ms']['mean']),
        'latency_p95_ms': float(summary['query_latency_ms']['p95']),
        'native_recall_at_100': float(summary['recall_at_100']),
        'native_candidate_upper_bound': float(
            summary['candidate_upper_bound']
        ),
    }


def bm25_export_cost(manifest_path: Path) -> dict[str, Any]:
    payload = json.loads(manifest_path.read_text(encoding='utf-8'))
    query_count = int(payload['query_count'])
    elapsed = float(payload['elapsed_seconds'])
    return {
        'export_mean_ms': (
            1000.0 * elapsed / query_count if query_count else 0.0
        ),
        'query_count': query_count,
    }


def load_bm25_storage(
    dsn: str,
    base_schema: str,
    datasets: Sequence[str],
) -> dict[str, int]:
    if not dsn:
        return {}
    import psycopg
    from psycopg import sql

    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            sql.SQL("""
                SELECT dataset, table_name
                FROM {}.dataset_manifest
                WHERE dataset = ANY(%s)
                  AND status = 'indexed'
            """).format(sql.Identifier(base_schema)),
            (list(datasets),),
        ).fetchall()
        output = {}
        for dataset, table_name in rows:
            relation = f'{base_schema}.{table_name}_bm25_idx'
            size = conn.execute(
                'SELECT pg_relation_size(%s::regclass)',
                (relation,),
            ).fetchone()
            if size is None:
                raise ValueError(f'missing BM25 relation: {relation}')
            output[str(dataset)] = int(size[0])
    missing = sorted(set(datasets) - set(output))
    if missing:
        raise ValueError(f'missing BM25 storage rows: {missing}')
    return output


def validate_relevance(
    dataset: str,
    traces: Mapping[str, Mapping[str, Mapping[str, tuple[float, int | None]]]],
) -> list[str]:
    query_sets = {frozenset(values) for values in traces.values()}
    if len(query_sets) != 1:
        raise ValueError(f'semantic query-set mismatch: {dataset}')
    queries = sorted(next(iter(query_sets)))
    reference = traces[ROUTES[0]]
    for query_id in queries:
        expected = {
            doc_id: grade
            for doc_id, (grade, _rank) in reference[query_id].items()
        }
        for route in ROUTES[1:]:
            actual = {
                doc_id: grade
                for doc_id, (grade, _rank) in traces[route][query_id].items()
            }
            if actual != expected:
                raise ValueError(
                    f'relevance mismatch: {dataset}/{query_id}/{route}'
                )
    return queries


def evaluate_route(
    queries: Sequence[str],
    trace: Mapping[str, Mapping[str, tuple[float, int | None]]],
    bm25: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    counts = {depth: Counter() for depth in DEPTHS}
    recalls = {
        depth: {'bm25': [], 'semantic': [], 'union': []}
        for depth in DEPTHS
    }
    weighted = {depth: Counter() for depth in DEPTHS}
    for query_id in queries:
        if query_id not in bm25:
            raise ValueError(f'missing BM25 query: {query_id}')
        relevant = trace[query_id]
        denominator = len(relevant)
        if denominator == 0:
            continue
        bm25_positions = bm25[query_id]
        for depth in DEPTHS:
            bm25_hits = 0
            semantic_hits = 0
            union_hits = 0
            for doc_id, (grade, semantic_rank) in relevant.items():
                bm25_hit = hit(bm25_positions.get(doc_id), depth)
                semantic_hit = hit(semantic_rank, depth)
                name = category(bm25_hit, semantic_hit)
                counts[depth][name] += 1
                weighted[depth][name] += grade
                bm25_hits += int(bm25_hit)
                semantic_hits += int(semantic_hit)
                union_hits += int(bm25_hit or semantic_hit)
            recalls[depth]['bm25'].append(bm25_hits / denominator)
            recalls[depth]['semantic'].append(semantic_hits / denominator)
            recalls[depth]['union'].append(union_hits / denominator)

    depths = {}
    for depth in DEPTHS:
        row = counts[depth]
        total = max(sum(row.values()), 1)
        bm25_misses = row['semantic_only'] + row['neither']
        union = recalls[depth]['union']
        bm25_recall = recalls[depth]['bm25']
        semantic_recall = recalls[depth]['semantic']
        depths[str(depth)] = {
            'pair_counts': dict(row),
            'weighted_pair_counts': dict(weighted[depth]),
            'bm25_recall': mean(bm25_recall),
            'semantic_recall': mean(semantic_recall),
            'union_recall': mean(union),
            'union_gain_over_bm25': mean(union) - mean(bm25_recall),
            'union_gain_over_semantic': mean(union) - mean(semantic_recall),
            'semantic_only_share': row['semantic_only'] / total,
            'bm25_only_share': row['bm25_only'] / total,
            'conditional_bm25_miss_recovery': (
                row['semantic_only'] / bm25_misses if bm25_misses else 0.0
            ),
            'relevant_overlap_jaccard': (
                row['both']
                / max(
                    row['both']
                    + row['bm25_only']
                    + row['semantic_only'],
                    1,
                )
            ),
        }
    return {'depths': depths}


def evaluate_dataset(
    dataset: str,
    *,
    semantic_root: Path,
    bm25_root: Path,
    bm25_storage_bytes: int | None,
) -> dict[str, Any]:
    traces = {
        route: load_semantic_trace(
            semantic_root / dataset / route / 'relevance-trace.jsonl'
        )
        for route in ROUTES
    }
    queries = validate_relevance(dataset, traces)
    bm25 = load_ranking_positions(
        bm25_root / dataset / 'bm25_rankings.jsonl'
    )
    missing = sorted(set(queries) - set(bm25))
    if missing:
        raise ValueError(f'BM25 query-set mismatch: {dataset}/{missing[:3]}')
    route_rows = {}
    for route in ROUTES:
        row = evaluate_route(queries, traces[route], bm25)
        row['native_cost'] = semantic_native_cost(
            semantic_root / dataset / route / 'summary.json'
        )
        recall_delta = abs(
            row['depths']['100']['semantic_recall']
            - row['native_cost']['native_recall_at_100']
        )
        cub_delta = abs(
            row['depths']['1000']['semantic_recall']
            - row['native_cost']['native_candidate_upper_bound']
        )
        if recall_delta > 1e-9 or cub_delta > 1e-9:
            raise ValueError(
                f'native metric mismatch: {dataset}/{route} '
                f'recall_delta={recall_delta} cub_delta={cub_delta}'
            )
        route_rows[route] = row
    bm25_cost = bm25_export_cost(
        bm25_root / dataset / 'bm25_rankings.manifest.json'
    )
    bm25_cost['storage_bytes'] = bm25_storage_bytes
    return {
        'dataset': dataset,
        'query_count': len(queries),
        'relevant_count': sum(
            len(values) for values in traces[ROUTES[0]].values()
        ),
        'bm25_cost': bm25_cost,
        'routes': route_rows,
    }


def aggregate_route(
    datasets: Sequence[Mapping[str, Any]],
    route: str,
) -> dict[str, Any]:
    storage_bytes = sum(
        int(row['routes'][route]['native_cost']['storage_bytes'])
        for row in datasets
    )
    output: dict[str, Any] = {
        'storage_bytes': storage_bytes,
        'latency_mean_ms': mean([
            row['routes'][route]['native_cost']['latency_mean_ms']
            for row in datasets
        ]),
        'latency_p95_ms': mean([
            row['routes'][route]['native_cost']['latency_p95_ms']
            for row in datasets
        ]),
        'depths': {},
    }
    for depth in DEPTHS:
        name = str(depth)
        rows = [row['routes'][route]['depths'][name] for row in datasets]
        pair_counts = Counter()
        for row in rows:
            pair_counts.update(row['pair_counts'])
        total = max(sum(pair_counts.values()), 1)
        bm25_misses = (
            pair_counts['semantic_only'] + pair_counts['neither']
        )
        semantic_only = pair_counts['semantic_only']
        storage_mib = storage_bytes / (1024.0 * 1024.0)
        output['depths'][name] = {
            'pair_counts': dict(pair_counts),
            'bm25_recall': mean([row['bm25_recall'] for row in rows]),
            'semantic_recall': mean([
                row['semantic_recall'] for row in rows
            ]),
            'union_recall': mean([row['union_recall'] for row in rows]),
            'union_gain_over_bm25': mean([
                row['union_gain_over_bm25'] for row in rows
            ]),
            'union_gain_over_semantic': mean([
                row['union_gain_over_semantic'] for row in rows
            ]),
            'semantic_only_share': mean([
                row['semantic_only_share'] for row in rows
            ]),
            'bm25_only_share': mean([
                row['bm25_only_share'] for row in rows
            ]),
            'conditional_bm25_miss_recovery': mean([
                row['conditional_bm25_miss_recovery'] for row in rows
            ]),
            'aggregate_semantic_only_share': semantic_only / total,
            'aggregate_bm25_miss_recovery': (
                semantic_only / bm25_misses if bm25_misses else 0.0
            ),
            'rescued_pairs_per_100_mib': (
                100.0 * semantic_only / storage_mib
                if storage_mib > 0.0
                else 0.0
            ),
        }
    return output


def decide(
    datasets: Sequence[Mapping[str, Any]],
    macro: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    gates = {}
    for route in ROUTES:
        macro_100 = macro[route]['depths']['100']
        macro_1000 = macro[route]['depths']['1000']
        positive_rows = sum(
            row['routes'][route]['depths']['100'][
                'semantic_only_share'
            ] >= 0.01
            for row in datasets
        )
        checks = {
            'semantic_signal_rows': positive_rows >= 3,
            'macro_semantic_only_share': (
                macro_100['semantic_only_share'] >= 0.01
            ),
            'macro_bm25_miss_recovery': (
                macro_100['conditional_bm25_miss_recovery'] >= 0.05
            ),
            'macro_candidate_gain': (
                macro_1000['union_gain_over_bm25'] >= 0.01
            ),
        }
        gates[route] = {
            'checks': checks,
            'pass': all(checks.values()),
            'positive_rows': positive_rows,
        }
    passing_trainable = [
        route
        for route in TRAINABLE_ROUTES
        if gates[route]['pass']
    ]
    selected = max(
        passing_trainable,
        key=lambda route: (
            macro[route]['depths']['100']['union_recall'],
            macro[route]['depths']['100'][
                'conditional_bm25_miss_recovery'
            ],
            -macro[route]['storage_bytes'],
        ),
        default=None,
    )
    product_reference = max(
        ROUTES,
        key=lambda route: (
            macro[route]['depths']['100']['union_recall'],
            -macro[route]['storage_bytes'],
        ),
    )
    return {
        'authorize_m1930b': selected is not None,
        'decision': (
            'authorize_deterministic_single_index_closure'
            if selected is not None
            else 'close_residual_parent_training'
        ),
        'gates': gates,
        'selected_trainable_parent': selected,
        'product_reference': product_reference,
    }


def render(payload: Mapping[str, Any]) -> str:
    decision = payload['decision']
    lines = [
        '# M1930A BM25/Semantic Complementarity Audit',
        '',
        f"Decision: **{decision['decision']}**.",
        '',
        'This is an evaluation-only parent-selection audit. The union columns',
        'measure capacity, not a deployable fusion policy.',
        '',
        '## Equal-Dataset Macro',
        '',
        '| Route | Sem-only @100 | BM25-miss recovery | Union R@100 | '
        'Union gain | Union CUB@1000 | CUB gain | Storage MiB | p95 ms | Gate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for route in ROUTES:
        row = payload['macro'][route]
        row_100 = row['depths']['100']
        row_1000 = row['depths']['1000']
        lines.append(
            f"| {route} | {row_100['semantic_only_share']:.4%} | "
            f"{row_100['conditional_bm25_miss_recovery']:.4%} | "
            f"{row_100['union_recall']:.6f} | "
            f"{row_100['union_gain_over_bm25']:+.6f} | "
            f"{row_1000['union_recall']:.6f} | "
            f"{row_1000['union_gain_over_bm25']:+.6f} | "
            f"{row['storage_bytes'] / (1024 ** 2):.2f} | "
            f"{row['latency_p95_ms']:.2f} | "
            f"{decision['gates'][route]['pass']} |"
        )
    lines.extend([
        '',
        'Selected trainable parent: '
        f"`{decision['selected_trainable_parent']}`. Product reference: "
        f"`{decision['product_reference']}`.",
        '',
        '## Per-Dataset Signal',
        '',
        '| Dataset | Route | BM25 R@100 | Semantic R@100 | Union R@100 | '
        'Sem-only | BM25-only | Union CUB@1000 | Storage MiB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset in payload['datasets']:
        for route in ROUTES:
            row = dataset['routes'][route]
            row_100 = row['depths']['100']
            row_1000 = row['depths']['1000']
            lines.append(
                f"| {dataset['dataset']} | {route} | "
                f"{row_100['bm25_recall']:.6f} | "
                f"{row_100['semantic_recall']:.6f} | "
                f"{row_100['union_recall']:.6f} | "
                f"{row_100['semantic_only_share']:.4%} | "
                f"{row_100['bm25_only_share']:.4%} | "
                f"{row_1000['union_recall']:.6f} | "
                f"{row['native_cost']['storage_bytes'] / (1024 ** 2):.2f} |"
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        'A passing result authorizes only M1930B deterministic one-index '
        'closure. It does not authorize residual training or product '
        'promotion. Standalone semantic storage is an upper-bound proxy; '
        'M1930B must measure the exact combined index frontier.',
    ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    datasets = [
        value.strip()
        for value in args.datasets.split(',')
        if value.strip()
    ]
    bm25_storage = load_bm25_storage(
        args.dsn,
        args.base_schema,
        datasets,
    )
    rows = [
        evaluate_dataset(
            dataset,
            semantic_root=args.semantic_root,
            bm25_root=args.bm25_root,
            bm25_storage_bytes=bm25_storage.get(dataset),
        )
        for dataset in datasets
    ]
    macro = {
        route: aggregate_route(rows, route)
        for route in ROUTES
    }
    decision = decide(rows, macro)
    payload = {
        'schema': SCHEMA,
        'qrels_usage': 'evaluation_only',
        'datasets': rows,
        'macro': macro,
        'decision': decision,
        'bm25_storage_bytes': sum(bm25_storage.values()),
    }
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render(payload), encoding='utf-8')
    print(
        f"[m1930a] decision={decision['decision']} "
        f"parent={decision['selected_trainable_parent']}",
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
