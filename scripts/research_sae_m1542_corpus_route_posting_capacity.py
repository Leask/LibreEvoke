#!/usr/bin/env python3
"""Audit document-only spherical route atoms for bounded dense admission."""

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

from audit_m1520_ursi_posting_surface import load_qrels, load_rankings, mean_fields
from build_m1520_ursi_codebook import iter_text_rows
from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    load_encoder,
    resolve_device,
)
from research_sae_m1541_pooled_dense_posting_capacity import (
    build_index,
    dense_rankings,
    document_rotation,
    empty_accumulator,
    encode_dense_rows,
    ordered_ids,
    record,
    ratio_at_least,
    summarize,
    tail_scores,
)


SCHEMA = 'm1542_corpus_route_posting_capacity_v1'


@dataclass(frozen=True)
class RouteIndex:
    centroids: np.ndarray
    postings: tuple[tuple[tuple[int, float], ...], ...]
    assignments_per_document: int

    @property
    def posting_edges(self) -> int:
        return sum(len(rows) for rows in self.postings)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--target-cell-size', type=int, default=16)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--assignment-counts', default='1,2')
    parser.add_argument('--budgets', default='0.08,0.15')
    parser.add_argument('--document-active', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1542)
    parser.add_argument('--clearml-project', default='II42/M1542')
    parser.add_argument(
        '--clearml-task',
        default='m1542-corpus-route-posting-capacity',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1542] {message}', flush=True)


def parse_float_csv(raw: str) -> list[float]:
    values = sorted({float(value.strip()) for value in raw.split(',') if value.strip()})
    if not values or any(value <= 0.0 or value > 1.0 for value in values):
        raise ValueError('budgets must be in (0, 1]')
    return values


def parse_int_csv(raw: str) -> list[int]:
    values = sorted({int(value.strip()) for value in raw.split(',') if value.strip()})
    if not values or any(value <= 0 for value in values):
        raise ValueError('integer values must be positive')
    return values


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms <= 1.0e-12] = 1.0
    return (matrix / norms).astype(np.float32)


def spherical_kmeans(
    documents: np.ndarray,
    *,
    clusters: int,
    iterations: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    if clusters <= 0 or clusters > len(documents):
        raise ValueError('invalid spherical k-means cluster count')
    rng = np.random.default_rng(seed)
    normalized = normalize_rows(documents)
    initial = rng.choice(len(normalized), size=clusters, replace=False)
    centroids = normalized[initial].copy()
    history = []
    assignments = np.zeros((len(documents),), dtype=np.int64)
    for iteration in range(iterations):
        similarities = normalized @ centroids.T
        new_assignments = np.argmax(similarities, axis=1).astype(np.int64)
        new_centroids = np.zeros_like(centroids)
        counts = np.bincount(new_assignments, minlength=clusters)
        for cluster in range(clusters):
            members = normalized[new_assignments == cluster]
            if len(members):
                new_centroids[cluster] = np.mean(members, axis=0)
        empty = np.flatnonzero(counts == 0)
        if len(empty):
            confidence = np.max(similarities, axis=1)
            replacements = np.argsort(confidence, kind='mergesort')[: len(empty)]
            for cluster, document in zip(empty, replacements, strict=True):
                new_centroids[int(cluster)] = normalized[int(document)]
                new_assignments[int(document)] = int(cluster)
        new_centroids = normalize_rows(new_centroids)
        changed = float(np.mean(new_assignments != assignments))
        objective = float(
            np.mean(
                np.sum(
                    normalized * new_centroids[new_assignments], axis=1
                )
            )
        )
        history.append(
            {
                'iteration': float(iteration + 1),
                'changed_fraction': changed,
                'mean_cosine': objective,
                'empty_clusters': float(len(empty)),
            }
        )
        assignments = new_assignments
        centroids = new_centroids
        if iteration > 0 and changed == 0.0:
            break
    return centroids, assignments, history


def build_route_index(
    documents: np.ndarray,
    centroids: np.ndarray,
    *,
    assignments_per_document: int,
) -> RouteIndex:
    if assignments_per_document > len(centroids):
        raise ValueError('too many route assignments')
    similarities = documents @ centroids.T
    if assignments_per_document == 1:
        assignments = np.argmax(similarities, axis=1)[:, None]
    else:
        assignments = np.argpartition(
            similarities,
            -assignments_per_document,
            axis=1,
        )[:, -assignments_per_document:]
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for document in range(len(documents)):
        for cluster in assignments[document].tolist():
            postings[int(cluster)].append(
                (int(document), float(similarities[document, cluster]))
            )
    output = []
    for cluster in range(len(centroids)):
        rows = postings.get(cluster, [])
        rows.sort(key=lambda item: (-item[1], item[0]))
        output.append(tuple(rows))
    return RouteIndex(
        centroids=centroids,
        postings=tuple(output),
        assignments_per_document=assignments_per_document,
    )


def route_candidates(
    index: RouteIndex,
    query: np.ndarray,
    *,
    candidate_budget: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Probe route lists until the exact unique-document budget is full."""
    route_scores = index.centroids @ query
    route_order = np.argsort(-route_scores, kind='mergesort')
    candidates: dict[int, float] = {}
    reads = 0
    probes = 0
    for cluster in route_order.tolist():
        if len(candidates) >= candidate_budget:
            break
        probes += 1
        query_route = float(route_scores[int(cluster)])
        for document, affinity in index.postings[int(cluster)]:
            if len(candidates) >= candidate_budget:
                break
            reads += 1
            score = query_route * float(affinity)
            if document in candidates:
                candidates[document] = max(candidates[document], score)
                continue
            candidates[document] = score
    indices = np.asarray(sorted(candidates), dtype=np.int64)
    scores = np.asarray(
        [candidates[int(document)] for document in indices],
        dtype=np.float32,
    )
    return indices, scores, reads, probes


def route_storage(
    route: RouteIndex,
    *,
    doc_count: int,
) -> dict[str, float]:
    centroid_bytes = route.centroids.size * 2
    posting_bytes = route.posting_edges * 6
    total = centroid_bytes + posting_bytes
    return {
        'centroids': float(len(route.centroids)),
        'posting_edges': float(route.posting_edges),
        'centroid_bytes_fp16': float(centroid_bytes),
        'posting_bytes': float(posting_bytes),
        'total_bytes': float(total),
        'bytes_per_document': float(total) / doc_count,
    }


def evaluate_dataset(
    dataset: str,
    *,
    args: argparse.Namespace,
    tokenizer: Any,
    encoder: Any,
    device: Any,
    budgets: Sequence[float],
    assignment_counts: Sequence[int],
) -> dict[str, Any]:
    dataset_root = args.data_root / dataset
    reference_root = args.reference_root / dataset
    documents = list(
        iter_text_rows(dataset_root / 'documents.jsonl', allow_empty=True)
    )
    all_queries = list(iter_text_rows(dataset_root / 'queries.jsonl'))
    qrels = load_qrels(reference_root / 'quality_qrels.json', dataset)
    queries = [row for row in all_queries if row.row_id in qrels]
    reference_bm25 = load_rankings(
        reference_root / 'bm25_rankings.jsonl', dataset
    )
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
    rotation = document_rotation(doc_matrix)
    rotated_docs = doc_matrix @ rotation
    rotated_queries = query_matrix @ rotation
    tail_index = build_index(
        doc_ids,
        rotated_docs,
        active=args.document_active,
        sketch_dims=args.sketch_dims,
    )
    cluster_count = int(math.ceil(len(documents) / args.target_cell_size))
    seed = args.seed + sum(ord(value) for value in dataset)
    centroids, _assignments, kmeans_history = spherical_kmeans(
        doc_matrix,
        clusters=cluster_count,
        iterations=args.kmeans_iterations,
        seed=seed,
    )
    routes = {
        count: build_route_index(
            doc_matrix,
            centroids,
            assignments_per_document=count,
        )
        for count in assignment_counts
    }
    variants = {
        'exact_bge_dense': empty_accumulator(),
        'reference_bm25': empty_accumulator(),
    }
    extra: dict[str, dict[str, list[float]]] = {}
    for count in assignment_counts:
        for budget in budgets:
            prefix = f'a{count}_b{int(round(budget * 100)):02d}'
            for suffix in ('route', 'dense_upper', 'tail256_int8'):
                name = f'{prefix}_{suffix}'
                variants[name] = empty_accumulator()
                extra[name] = {'probes': []}
    doc_count = len(documents)
    for query_index, (query_id, dense_row) in enumerate(
        zip(query_ids, dense, strict=True)
    ):
        qrel = qrels[query_id]
        exact_scores = doc_matrix @ query_matrix[query_index]
        record(
            variants['exact_bge_dense'],
            ranking=dense_row,
            touched=set(dense_row),
            dense=dense_row,
            qrel=qrel,
            posting_reads=doc_count,
            raw_union=doc_count,
            reranked=doc_count,
            doc_count=doc_count,
        )
        bm25_row = reference_bm25[query_id]
        record(
            variants['reference_bm25'],
            ranking=bm25_row,
            touched=set(bm25_row),
            dense=dense_row,
            qrel=qrel,
            posting_reads=0,
            raw_union=len(bm25_row),
            reranked=len(bm25_row),
            doc_count=doc_count,
        )
        for count, route in routes.items():
            for budget in budgets:
                prefix = f'a{count}_b{int(round(budget * 100)):02d}'
                candidate_budget = max(100, int(math.ceil(doc_count * budget)))
                candidates, route_scores, reads, probes = route_candidates(
                    route,
                    query_matrix[query_index],
                    candidate_budget=candidate_budget,
                )
                rows = {
                    f'{prefix}_route': route_scores,
                    f'{prefix}_dense_upper': exact_scores[candidates],
                    f'{prefix}_tail256_int8': tail_scores(
                        tail_index,
                        candidates,
                        rotated_queries[query_index],
                    ),
                }
                touched = {doc_ids[int(value)] for value in candidates}
                for name, scores in rows.items():
                    ranking = ordered_ids(
                        doc_ids,
                        candidates,
                        scores,
                        limit=args.candidate_k,
                    )
                    record(
                        variants[name],
                        ranking=ranking,
                        touched=touched,
                        dense=dense_row,
                        qrel=qrel,
                        posting_reads=reads,
                        raw_union=len(candidates),
                        reranked=len(candidates),
                        doc_count=doc_count,
                    )
                    extra[name]['probes'].append(float(probes))
    summaries = {name: summarize(value) for name, value in variants.items()}
    for name, values in extra.items():
        summaries[name]['route_probes_mean'] = statistics.fmean(values['probes'])
        summaries[name]['route_probes_p95'] = float(
            np.percentile(values['probes'], 95)
        )
    return {
        'dataset': dataset,
        'documents': doc_count,
        'queries': len(queries),
        'cluster_count': cluster_count,
        'kmeans_history': kmeans_history,
        'route_storage': {
            str(count): route_storage(route, doc_count=doc_count)
            for count, route in routes.items()
        },
        'variants': summaries,
    }


def route_gate(
    datasets: Sequence[dict[str, Any]],
    *,
    assignments: int,
) -> dict[str, Any]:
    passes = 0
    safe = True
    rows = []
    prefix = f'a{assignments}_b15'
    read_limit = 0.151 if assignments == 1 else 0.301
    for dataset in datasets:
        variants = dataset['variants']
        dense = variants['exact_bge_dense']['quality']
        upper = variants[f'{prefix}_dense_upper']
        tail = variants[f'{prefix}_tail256_int8']
        quality = tail['quality']
        checks = {
            'recall_pass': ratio_at_least(
                quality['recall_at_100'], dense['recall_at_100'], 0.95
            ),
            'ndcg_pass': ratio_at_least(
                quality['ndcg_at_10'], dense['ndcg_at_10'], 0.95
            ),
            'candidate_upper_bound_pass': ratio_at_least(
                quality['candidate_upper_bound'],
                dense['candidate_upper_bound'],
                0.95,
            ),
            'admission_overlap_pass': upper['dense_overlap_at_100'] >= 0.90,
            'union_pass': tail['raw_union_ratio_mean'] <= 0.151,
            'read_pass': tail['posting_read_ratio_mean'] <= read_limit,
        }
        row_safe = (
            ratio_at_least(
                quality['recall_at_100'], dense['recall_at_100'], 0.90
            )
            and ratio_at_least(
                quality['ndcg_at_10'], dense['ndcg_at_10'], 0.90
            )
        )
        passed = all(checks.values())
        passes += int(passed)
        safe &= row_safe
        rows.append(
            {
                'dataset': dataset['dataset'],
                **checks,
                'row_safe': row_safe,
                'pass': passed,
            }
        )
    return {
        'assignments_per_document': assignments,
        'dataset_passes': passes,
        'no_catastrophic_regression': safe,
        'scale_authorized': passes >= 2 and safe,
        'datasets': rows,
    }


def macro_rows(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for name in datasets[0]['variants']:
        rows = [dataset['variants'][name] for dataset in datasets]
        output[name] = {
            'quality': mean_fields([row['quality'] for row in rows]),
            'dense_overlap_at_10': statistics.fmean(
                row['dense_overlap_at_10'] for row in rows
            ),
            'dense_overlap_at_100': statistics.fmean(
                row['dense_overlap_at_100'] for row in rows
            ),
            'posting_read_ratio_mean': statistics.fmean(
                row['posting_read_ratio_mean'] for row in rows
            ),
            'raw_union_ratio_mean': statistics.fmean(
                row['raw_union_ratio_mean'] for row in rows
            ),
            'rerank_ratio_mean': statistics.fmean(
                row['rerank_ratio_mean'] for row in rows
            ),
        }
        if 'route_probes_mean' in rows[0]:
            output[name]['route_probes_mean'] = statistics.fmean(
                row['route_probes_mean'] for row in rows
            )
    return output


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1542 Corpus-Route Posting Capacity Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Gates',
        '',
    ]
    for key, gate in payload['gates'].items():
        lines.append(
            f"- {key}: `{gate['dataset_passes']}/3`, "
            f"scale=`{gate['scale_authorized']}`"
        )
    lines.extend(
        [
            '',
            '## Primary 15% Surface',
            '',
            '| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Reads | Union | Probes |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset in payload['datasets']:
        for source in (
            'exact_bge_dense',
            'reference_bm25',
            'a1_b15_dense_upper',
            'a1_b15_tail256_int8',
            'a2_b15_dense_upper',
            'a2_b15_tail256_int8',
        ):
            row = dataset['variants'][source]
            quality = row['quality']
            probes = row.get('route_probes_mean', 0.0)
            lines.append(
                f"| {dataset['dataset']} | {source} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['posting_read_ratio_mean']:.6f} | "
                f"{row['raw_union_ratio_mean']:.6f} | {probes:.2f} |"
            )
    lines.extend(['', '## Interpretation', '', payload['interpretation']])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    budgets = parse_float_csv(args.budgets)
    assignment_counts = parse_int_csv(args.assignment_counts)
    if 0.15 not in budgets or assignment_counts != [1, 2]:
        raise ValueError('predeclared M1542 gate requires budgets including 0.15 and assignments 1,2')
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
                budgets=budgets,
                assignment_counts=assignment_counts,
            )
        )
    gates = {
        f'a{count}': route_gate(datasets, assignments=count)
        for count in assignment_counts
    }
    if gates['a1']['scale_authorized']:
        decision = 'promote_single_route_to_native_unified_test'
        interpretation = (
            'Single-assignment corpus routes passed the exact admission, '
            'quality, and traversal gates. The next authorized step is a '
            'native fixed lexical plus semantic posting test.'
        )
    elif gates['a2']['scale_authorized']:
        decision = 'promote_dual_route_to_native_unified_test'
        interpretation = (
            'Only dual-assignment routes passed. Preserve the measured route '
            'edge overhead and validate it in the native unified index.'
        )
    else:
        decision = 'stop_pooled_bge_route_posting_source'
        interpretation = (
            'Neither qrels-free corpus route preserved enough dense retrieval '
            'quality under the exact union gate. Do not train a route output '
            'head; use a real ANN index for this dense geometry.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only',
        'datasets': datasets,
        'macro': macro_rows(datasets),
        'gates': gates,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1542-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
