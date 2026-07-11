#!/usr/bin/env python3
"""Audit dense-neighborhood graph routes as bounded posting atoms."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from audit_m1520_ursi_posting_surface import load_qrels, mean_fields
from build_m1520_ursi_codebook import iter_text_rows
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    load_encoder,
    resolve_device,
)
from research_sae_m1541_pooled_dense_posting_capacity import (
    dense_rankings,
    empty_accumulator,
    encode_dense_rows,
    ordered_ids,
    overlap,
    ratio_at_least,
    record,
    summarize,
)
from research_sae_m1542_corpus_route_posting_capacity import (
    RouteIndex,
    build_route_index,
    normalize_rows,
    route_candidates,
    route_storage,
    spherical_kmeans,
)


SCHEMA = 'm1560_dense_neighborhood_posting_v1'
VARIANTS = (
    'centroid_dual_centroid',
    'centroid_dual_oracle',
    'graph_dual_centroid',
    'graph_dual_oracle',
)


@dataclass(frozen=True)
class RouteSurface:
    index: RouteIndex
    assignments: np.ndarray
    edge_coverage_at_k: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--m1542-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--target-cell-size', type=int, default=16)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--graph-k', type=int, default=32)
    parser.add_argument('--candidate-budget', type=float, default=0.15)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1542)
    parser.add_argument('--clearml-project', default='II42/M1560')
    parser.add_argument(
        '--clearml-task',
        default='m1560a-dense-neighborhood-posting-capacity',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1560] {message}', flush=True)


def top_routes(similarities: np.ndarray, count: int) -> np.ndarray:
    if count <= 0 or count > similarities.shape[1]:
        raise ValueError('invalid route count')
    selected = np.argpartition(similarities, -count, axis=1)[:, -count:]
    scores = np.take_along_axis(similarities, selected, axis=1)
    order = np.argsort(-scores, axis=1, kind='mergesort')
    return np.take_along_axis(selected, order, axis=1).astype(np.int64)


def exact_document_neighbors(
    documents: np.ndarray,
    *,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    normalized = normalize_rows(documents)
    if k <= 0 or k >= len(normalized):
        raise ValueError('graph-k must be between 1 and document_count - 1')
    similarities = normalized @ normalized.T
    np.fill_diagonal(similarities, -np.inf)
    selected = np.argpartition(similarities, -k, axis=1)[:, -k:]
    scores = np.take_along_axis(similarities, selected, axis=1)
    order = np.argsort(-scores, axis=1, kind='mergesort')
    neighbors = np.take_along_axis(selected, order, axis=1).astype(np.int64)
    neighbor_scores = np.take_along_axis(scores, order, axis=1).astype(
        np.float32
    )
    return neighbors, neighbor_scores


def graph_dual_assignments(
    documents: np.ndarray,
    centroids: np.ndarray,
    neighbors: np.ndarray,
    neighbor_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    centroid_scores = documents @ centroids.T
    centroid_dual = top_routes(centroid_scores, 2)
    primary = centroid_dual[:, 0]
    assignments = np.empty_like(centroid_dual)
    weights = np.empty_like(centroid_dual, dtype=np.float32)
    assignments[:, 0] = primary
    weights[:, 0] = centroid_scores[np.arange(len(documents)), primary]
    for document in range(len(documents)):
        mass: dict[int, float] = defaultdict(float)
        count: dict[int, int] = defaultdict(int)
        for neighbor, score in zip(
            neighbors[document].tolist(),
            neighbor_scores[document].tolist(),
            strict=True,
        ):
            route = int(primary[int(neighbor)])
            if route == int(primary[document]):
                continue
            mass[route] += max(float(score), 0.0)
            count[route] += 1
        if mass:
            secondary = min(
                mass,
                key=lambda route: (
                    -mass[route],
                    -(mass[route] / max(count[route], 1)),
                    route,
                ),
            )
            weight = mass[secondary] / max(count[secondary], 1)
        else:
            secondary = int(centroid_dual[document, 1])
            weight = float(centroid_scores[document, secondary])
        assignments[document, 1] = secondary
        weights[document, 1] = weight
    return assignments, weights


def assignment_weights(
    documents: np.ndarray,
    centroids: np.ndarray,
    assignments: np.ndarray,
) -> np.ndarray:
    similarities = documents @ centroids.T
    return np.take_along_axis(similarities, assignments, axis=1).astype(
        np.float32
    )


def build_assigned_route_index(
    centroids: np.ndarray,
    assignments: np.ndarray,
    weights: np.ndarray,
) -> RouteIndex:
    if assignments.shape != weights.shape:
        raise ValueError('route assignments and weights must align')
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for document in range(len(assignments)):
        routes = assignments[document].tolist()
        if len(set(routes)) != len(routes):
            raise ValueError(f'duplicate route assignment for document {document}')
        for offset, route in enumerate(routes):
            postings[int(route)].append(
                (document, float(weights[document, offset]))
            )
    output = []
    for route in range(len(centroids)):
        rows = postings.get(route, [])
        rows.sort(key=lambda item: (-item[1], item[0]))
        output.append(tuple(rows))
    return RouteIndex(
        centroids=centroids,
        postings=tuple(output),
        assignments_per_document=assignments.shape[1],
    )


def graph_edge_coverage(
    assignments: np.ndarray,
    neighbors: np.ndarray,
) -> float:
    covered = 0
    total = int(neighbors.size)
    route_sets = [set(row.tolist()) for row in assignments]
    for document in range(len(assignments)):
        own = route_sets[document]
        covered += sum(
            bool(own & route_sets[int(neighbor)])
            for neighbor in neighbors[document]
        )
    return covered / float(max(total, 1))


def consume_route(
    posting: Sequence[tuple[int, float]],
    candidates: set[int],
    *,
    budget: int,
) -> tuple[list[int], int]:
    additions = []
    reads = 0
    for document, _weight in posting:
        if len(candidates) + len(additions) >= budget:
            break
        reads += 1
        if document in candidates or document in additions:
            continue
        additions.append(int(document))
    return additions, reads


def oracle_route_candidates(
    index: RouteIndex,
    query: np.ndarray,
    dense_targets: set[int],
    *,
    candidate_budget: int,
) -> tuple[np.ndarray, int, int]:
    candidates: set[int] = set()
    selected: set[int] = set()
    reads = 0
    while len(candidates) < candidate_budget:
        uncovered = dense_targets - candidates
        if not uncovered:
            break
        best: tuple[tuple[float, int, int, int], int, list[int], int] | None
        best = None
        for route, posting in enumerate(index.postings):
            if route in selected or not posting:
                continue
            additions, preview_reads = consume_route(
                posting,
                candidates,
                budget=candidate_budget,
            )
            if not additions:
                continue
            gain = len(uncovered & set(additions))
            if gain <= 0:
                continue
            key = (
                gain / float(len(additions)),
                gain,
                -len(additions),
                -route,
            )
            if best is None or key > best[0]:
                best = (key, route, additions, preview_reads)
        if best is None:
            break
        _key, route, additions, preview_reads = best
        selected.add(route)
        candidates.update(additions)
        reads += preview_reads
    route_scores = index.centroids @ query
    route_order = np.argsort(-route_scores, kind='mergesort')
    for route in route_order.tolist():
        if len(candidates) >= candidate_budget:
            break
        if int(route) in selected:
            continue
        additions, route_reads = consume_route(
            index.postings[int(route)],
            candidates,
            budget=candidate_budget,
        )
        selected.add(int(route))
        candidates.update(additions)
        reads += route_reads
    return (
        np.asarray(sorted(candidates), dtype=np.int64),
        reads,
        len(selected),
    )


def new_accumulator() -> dict[str, Any]:
    output = empty_accumulator()
    output['overlap_256'] = []
    output['probes'] = []
    return output


def record_variant(
    accumulator: dict[str, Any],
    *,
    ranking: Sequence[str],
    candidates: np.ndarray,
    dense: Sequence[str],
    qrel: dict[str, float],
    posting_reads: int,
    probes: int,
    doc_ids: Sequence[str],
) -> None:
    touched = {doc_ids[int(value)] for value in candidates}
    record(
        accumulator,
        ranking=ranking,
        touched=touched,
        dense=dense,
        qrel=qrel,
        posting_reads=posting_reads,
        raw_union=len(candidates),
        reranked=len(candidates),
        doc_count=len(doc_ids),
    )
    accumulator['overlap_256'].append(overlap(ranking, dense, 256))
    accumulator['probes'].append(float(probes))


def summarize_variant(accumulator: Mapping[str, Any]) -> dict[str, Any]:
    output = summarize(accumulator)
    output['dense_overlap_at_256'] = statistics.fmean(
        accumulator['overlap_256']
    )
    output['route_probes_mean'] = statistics.fmean(accumulator['probes'])
    output['route_probes_p95'] = float(
        np.percentile(accumulator['probes'], 95)
    )
    return output


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    encoder: Any,
    device: Any,
) -> dict[str, Any]:
    dataset_root = args.data_root / dataset
    reference_root = args.reference_root / dataset
    documents = list(
        iter_text_rows(dataset_root / 'documents.jsonl', allow_empty=True)
    )
    all_queries = list(iter_text_rows(dataset_root / 'queries.jsonl'))
    qrels = load_qrels(reference_root / 'quality_qrels.json', dataset)
    queries = [row for row in all_queries if row.row_id in qrels]
    log(f'encoding dataset={dataset} docs={len(documents)} queries={len(queries)}')
    doc_matrix = encode_dense_rows(
        documents,
        kind='document',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        query_prefix=args.query_prefix,
    )
    query_matrix = encode_dense_rows(
        queries,
        kind='query',
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
        batch_size=args.batch_size,
        max_length=args.query_max_length,
        query_prefix=args.query_prefix,
    )
    doc_ids = [row.row_id for row in documents]
    query_ids = [row.row_id for row in queries]
    dense = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    cluster_count = int(math.ceil(len(documents) / args.target_cell_size))
    seed = args.seed + sum(ord(value) for value in dataset)
    centroids, _primary, history = spherical_kmeans(
        doc_matrix,
        clusters=cluster_count,
        iterations=args.kmeans_iterations,
        seed=seed,
    )
    centroid_scores = doc_matrix @ centroids.T
    centroid_assignments = top_routes(centroid_scores, 2)
    centroid_index = build_route_index(
        doc_matrix,
        centroids,
        assignments_per_document=2,
    )
    neighbors, neighbor_scores = exact_document_neighbors(
        doc_matrix,
        k=args.graph_k,
    )
    graph_assignments, graph_weights = graph_dual_assignments(
        doc_matrix,
        centroids,
        neighbors,
        neighbor_scores,
    )
    graph_index = build_assigned_route_index(
        centroids,
        graph_assignments,
        graph_weights,
    )
    centroid_surface = RouteSurface(
        index=centroid_index,
        assignments=centroid_assignments,
        edge_coverage_at_k=graph_edge_coverage(
            centroid_assignments, neighbors
        ),
    )
    graph_surface = RouteSurface(
        index=graph_index,
        assignments=graph_assignments,
        edge_coverage_at_k=graph_edge_coverage(graph_assignments, neighbors),
    )
    candidate_budget = max(
        100,
        int(math.ceil(len(documents) * args.candidate_budget)),
    )
    variants = {name: new_accumulator() for name in VARIANTS}
    dense_accumulator = new_accumulator()
    id_to_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    for query_index, (query_id, dense_row) in enumerate(
        zip(query_ids, dense, strict=True)
    ):
        qrel = qrels[query_id]
        exact_scores = doc_matrix @ query_matrix[query_index]
        dense_indices = np.asarray(
            [id_to_index[doc_id] for doc_id in dense_row],
            dtype=np.int64,
        )
        record_variant(
            dense_accumulator,
            ranking=dense_row,
            candidates=dense_indices,
            dense=dense_row,
            qrel=qrel,
            posting_reads=len(documents),
            probes=0,
            doc_ids=doc_ids,
        )
        for prefix, surface in (
            ('centroid_dual', centroid_surface),
            ('graph_dual', graph_surface),
        ):
            centroid_candidates, _route_scores, reads, probes = route_candidates(
                surface.index,
                query_matrix[query_index],
                candidate_budget=candidate_budget,
            )
            oracle_candidates, oracle_reads, oracle_probes = (
                oracle_route_candidates(
                    surface.index,
                    query_matrix[query_index],
                    set(dense_indices[:100].tolist()),
                    candidate_budget=candidate_budget,
                )
            )
            for policy, candidates, policy_reads, policy_probes in (
                (
                    'centroid',
                    centroid_candidates,
                    reads,
                    probes,
                ),
                (
                    'oracle',
                    oracle_candidates,
                    oracle_reads,
                    oracle_probes,
                ),
            ):
                ranking = ordered_ids(
                    doc_ids,
                    candidates,
                    exact_scores[candidates],
                    limit=args.candidate_k,
                )
                record_variant(
                    variants[f'{prefix}_{policy}'],
                    ranking=ranking,
                    candidates=candidates,
                    dense=dense_row,
                    qrel=qrel,
                    posting_reads=policy_reads,
                    probes=policy_probes,
                    doc_ids=doc_ids,
                )
    return {
        'cluster_count': cluster_count,
        'dataset': dataset,
        'documents': len(documents),
        'graph_k': args.graph_k,
        'kmeans_history': history,
        'queries': len(queries),
        'route_surfaces': {
            'centroid_dual': {
                'edge_coverage_at_k': centroid_surface.edge_coverage_at_k,
                'storage': route_storage(
                    centroid_surface.index,
                    doc_count=len(documents),
                ),
            },
            'graph_dual': {
                'edge_coverage_at_k': graph_surface.edge_coverage_at_k,
                'storage': route_storage(
                    graph_surface.index,
                    doc_count=len(documents),
                ),
            },
        },
        'variants': {
            'exact_bge_dense': summarize_variant(dense_accumulator),
            **{
                name: summarize_variant(accumulator)
                for name, accumulator in variants.items()
            },
        },
    }


def macro_rows(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for name in datasets[0]['variants']:
        rows = [dataset['variants'][name] for dataset in datasets]
        output[name] = {
            'dense_overlap_at_10': statistics.fmean(
                row['dense_overlap_at_10'] for row in rows
            ),
            'dense_overlap_at_100': statistics.fmean(
                row['dense_overlap_at_100'] for row in rows
            ),
            'dense_overlap_at_256': statistics.fmean(
                row['dense_overlap_at_256'] for row in rows
            ),
            'posting_read_ratio_mean': statistics.fmean(
                row['posting_read_ratio_mean'] for row in rows
            ),
            'quality': mean_fields([row['quality'] for row in rows]),
            'raw_union_ratio_mean': statistics.fmean(
                row['raw_union_ratio_mean'] for row in rows
            ),
            'route_probes_mean': statistics.fmean(
                row['route_probes_mean'] for row in rows
            ),
        }
    return output


def parity_check(
    datasets: Sequence[dict[str, Any]],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    reference_by_name = {
        str(row['dataset']): row for row in reference['datasets']
    }
    comparisons = []
    max_abs = 0.0
    fields = (
        'dense_overlap_at_10',
        'dense_overlap_at_100',
        'posting_read_ratio_mean',
        'raw_union_ratio_mean',
    )
    for dataset in datasets:
        name = str(dataset['dataset'])
        current = dataset['variants']['centroid_dual_centroid']
        frozen = reference_by_name[name]['variants']['a2_b15_dense_upper']
        deltas = {}
        for field in fields:
            delta = float(current[field]) - float(frozen[field])
            deltas[field] = delta
            max_abs = max(max_abs, abs(delta))
        comparisons.append({'dataset': name, 'deltas': deltas})
    return {
        'comparisons': comparisons,
        'max_abs_delta': max_abs,
        'passed': max_abs <= 1.0e-9,
    }


def route_gates(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
    parity: Mapping[str, Any],
) -> dict[str, Any]:
    oracle = macro['graph_dual_oracle']
    centroid = macro['graph_dual_centroid']
    baseline_oracle = macro['centroid_dual_oracle']
    codebook_rows = []
    query_rows = []
    for dataset in datasets:
        dense = dataset['variants']['exact_bge_dense']['quality']
        oracle_row = dataset['variants']['graph_dual_oracle']
        centroid_row = dataset['variants']['graph_dual_centroid']
        codebook_rows.append({
            'dataset': dataset['dataset'],
            'o100_pass': oracle_row['dense_overlap_at_100'] >= 0.90,
            'read_pass': oracle_row['posting_read_ratio_mean'] <= 0.301,
            'union_pass': oracle_row['raw_union_ratio_mean'] <= 0.151,
        })
        query_rows.append({
            'dataset': dataset['dataset'],
            'ndcg_pass': ratio_at_least(
                centroid_row['quality']['ndcg_at_10'],
                dense['ndcg_at_10'],
                0.95,
            ),
            'o100_pass': centroid_row['dense_overlap_at_100'] >= 0.85,
            'read_pass': centroid_row['posting_read_ratio_mean'] <= 0.301,
            'recall_pass': ratio_at_least(
                centroid_row['quality']['recall_at_100'],
                dense['recall_at_100'],
                0.95,
            ),
            'union_pass': centroid_row['raw_union_ratio_mean'] <= 0.151,
        })
    codebook_checks = {
        'macro_o100': oracle['dense_overlap_at_100'] >= 0.95,
        'macro_o256': oracle['dense_overlap_at_256'] >= 0.90,
        'rows': all(all(value for key, value in row.items() if key != 'dataset')
                    for row in codebook_rows),
    }
    query_checks = {
        'macro_o100': centroid['dense_overlap_at_100'] >= 0.90,
        'rows': all(all(value for key, value in row.items() if key != 'dataset')
                    for row in query_rows),
    }
    oracle_gain = (
        oracle['dense_overlap_at_100']
        - baseline_oracle['dense_overlap_at_100']
    )
    extension = (
        parity['passed']
        and 0.90 <= oracle['dense_overlap_at_100'] < 0.95
        and oracle_gain >= 0.03
    )
    return {
        'codebook': {
            'checks': codebook_checks,
            'passed': parity['passed'] and all(codebook_checks.values()),
            'rows': codebook_rows,
        },
        'fanout4_extension_authorized': extension,
        'graph_oracle_o100_gain': oracle_gain,
        'query_router': {
            'checks': query_checks,
            'passed': parity['passed'] and all(query_checks.values()),
            'rows': query_rows,
        },
    }


def decision(gates: Mapping[str, Any], parity: Mapping[str, Any]) -> str:
    if not parity['passed']:
        return 'stop_evaluator_parity_failure'
    if gates['codebook']['passed'] and gates['query_router']['passed']:
        return 'authorize_m1562_unified_semantic_lexical_postings'
    if gates['codebook']['passed']:
        return 'authorize_m1561_text_to_route_compiler'
    if gates['fanout4_extension_authorized']:
        return 'authorize_m1560b_graph_fanout4_capacity'
    return 'stop_graph_route_source_before_training'


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1560A Dense-Neighborhood Posting Capacity',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"- M1542 parity max abs: `{payload['parity']['max_abs_delta']:.3e}`",
        f"- M1542 parity passed: `{payload['parity']['passed']}`",
        '',
        '## Dense Candidate Surface',
        '',
        '| Dataset | Variant | O@100 | O@256 | Recall@100 | NDCG@10 | CUB | Reads | Union |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset in payload['datasets']:
        for name in ('exact_bge_dense', *VARIANTS):
            row = dataset['variants'][name]
            quality = row['quality']
            lines.append(
                f"| {dataset['dataset']} | `{name}` | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['posting_read_ratio_mean']:.6f} | "
                f"{row['raw_union_ratio_mean']:.6f} |"
            )
    lines.extend([
        '',
        '## Route Structure',
        '',
        '| Dataset | Centroid edge coverage | Graph edge coverage |',
        '| --- | ---: | ---: |',
    ])
    for dataset in payload['datasets']:
        routes = dataset['route_surfaces']
        lines.append(
            f"| {dataset['dataset']} | "
            f"{routes['centroid_dual']['edge_coverage_at_k']:.6f} | "
            f"{routes['graph_dual']['edge_coverage_at_k']:.6f} |"
        )
    lines.extend([
        '',
        '## Gates',
        '',
        f"- Codebook: `{payload['gates']['codebook']['passed']}`",
        f"- Query router: `{payload['gates']['query_router']['passed']}`",
        '- Graph oracle O@100 gain over centroid oracle: '
        f"`{payload['gates']['graph_oracle_o100_gain']:+.6f}`",
        '- Fanout4 extension: '
        f"`{payload['gates']['fanout4_extension_authorized']}`",
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    args = parse_args()
    if abs(args.candidate_budget - 0.15) > 1.0e-12:
        raise ValueError('M1560A requires the frozen 15% candidate budget')
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    task = init_clearml(args)
    tokenizer, encoder = load_encoder(args.model_path, device)
    datasets = []
    names = [value.strip() for value in args.datasets.split(',') if value.strip()]
    for dataset in names:
        datasets.append(
            evaluate_dataset(
                dataset,
                args=args,
                tokenizer=tokenizer,
                encoder=encoder,
                device=device,
            )
        )
    macro = macro_rows(datasets)
    reference = json.loads(args.m1542_summary.read_text(encoding='utf-8'))
    parity = parity_check(datasets, reference)
    gates = route_gates(datasets, macro, parity)
    payload = {
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'datasets': datasets,
        'decision': decision(gates, parity),
        'elapsed_seconds': time.time() - started,
        'gates': gates,
        'macro': macro,
        'parity': parity,
        'qrels_usage': 'evaluation_only',
        'schema': SCHEMA,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1560a-summary', artifact_object=str(json_path))
        task.close()
    log(
        f"decision={payload['decision']} "
        f"elapsed={payload['elapsed_seconds']:.1f}s"
    )


if __name__ == '__main__':
    main()
