#!/usr/bin/env python3
"""Audit an overlapping random-hyperplane posting source."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from audit_m1566_hi2_unified_source import file_sha256, save_surface
from audit_m1568_document_term_admission import evaluate_candidates
from research_sae_m1540_latent_terms_reproduction import init_clearml
from research_sae_m1541_pooled_dense_posting_capacity import dense_rankings
from research_sae_m1563_soar_spilled_route import load_matching_qrels


SCHEMA = 'm1571_overlapping_lsh_posting_v1'
BUDGETS = (1000, 1256, 2048)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', type=Path, required=True)
    parser.add_argument('--basis-sha256', required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--m1565-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa')
    parser.add_argument('--tables', type=int, default=16)
    parser.add_argument('--bits', type=int, default=12)
    parser.add_argument('--probe-radius', type=int, default=2)
    parser.add_argument('--candidate-budgets', default='1000,1256,2048')
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=1571)
    parser.add_argument('--clearml-project', default='II42/M1571')
    parser.add_argument(
        '--clearml-task',
        default='m1571a-overlapping-lsh-posting',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1571] {message}', flush=True)


def parse_budgets(raw: str) -> tuple[int, ...]:
    budgets = tuple(int(value.strip()) for value in raw.split(',') if value)
    if budgets != BUDGETS:
        raise ValueError(f'M1571 budgets must be {BUDGETS}')
    return budgets


def random_hyperplanes(
    *,
    tables: int,
    dimensions: int,
    bits: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output = np.empty((tables, dimensions, bits), dtype=np.float32)
    for table in range(tables):
        raw = rng.standard_normal((dimensions, bits))
        orthogonal, _upper = np.linalg.qr(raw, mode='reduced')
        output[table] = orthogonal.astype(np.float32, copy=False)
    return output


def hash_codes(matrix: np.ndarray, hyperplanes: np.ndarray) -> np.ndarray:
    tables = hyperplanes.shape[0]
    bits = hyperplanes.shape[2]
    codes = np.zeros((len(matrix), tables), dtype=np.uint16)
    powers = (np.uint16(1) << np.arange(bits, dtype=np.uint16))
    for table in range(tables):
        signs = matrix @ hyperplanes[table] >= 0.0
        codes[:, table] = np.sum(
            signs.astype(np.uint16) * powers[None, :],
            axis=1,
            dtype=np.uint16,
        )
    return codes


def build_postings(
    codes: np.ndarray,
    *,
    bits: int,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    buckets = 1 << bits
    rows: dict[int, list[int]] = defaultdict(list)
    for document in range(codes.shape[0]):
        for table in range(codes.shape[1]):
            key = table * buckets + int(codes[document, table])
            rows[key].append(document)
    postings = {
        key: np.asarray(documents, dtype=np.int32)
        for key, documents in rows.items()
    }
    loads = np.asarray([len(documents) for documents in postings.values()])
    probabilities = loads.astype(np.float64) / float(np.sum(loads))
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    return postings, {
        'key_space': codes.shape[1] * buckets,
        'nonempty_keys': len(postings),
        'postings': int(np.sum(loads)),
        'postings_per_document': codes.shape[1],
        'mean_nonempty_key_load': float(np.mean(loads)),
        'p95_nonempty_key_load': float(np.percentile(loads, 95)),
        'max_key_load': int(np.max(loads)),
        'max_df_ratio': float(np.max(loads) / codes.shape[0]),
        'normalized_load_entropy': entropy / math.log(max(len(postings), 2)),
    }


def query_probes(
    query: np.ndarray,
    hyperplanes: np.ndarray,
    *,
    radius: int,
) -> tuple[list[int], np.ndarray]:
    if radius != 2:
        raise ValueError('M1571 probe radius must remain 2')
    tables = hyperplanes.shape[0]
    bits = hyperplanes.shape[2]
    buckets = 1 << bits
    projections = np.empty((tables, bits), dtype=np.float32)
    probes = []
    for table in range(tables):
        values = query @ hyperplanes[table]
        projections[table] = values
        code = 0
        for bit, value in enumerate(values.tolist()):
            code |= int(value >= 0.0) << bit
        probes.append((0.0, 0, table, table * buckets + code))
        margins = np.abs(values)
        for bit in range(bits):
            flipped = code ^ (1 << bit)
            probes.append((
                float(margins[bit]),
                1,
                table,
                table * buckets + flipped,
            ))
        for first, second in itertools.combinations(range(bits), 2):
            flipped = code ^ (1 << first) ^ (1 << second)
            probes.append((
                float(margins[first] + margins[second]),
                2,
                table,
                table * buckets + flipped,
            ))
    probes.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    return [row[3] for row in probes], projections


def take_buckets(
    postings: Mapping[int, np.ndarray],
    ordered_keys: Sequence[int],
    *,
    document_count: int,
    budget: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    seen = np.zeros((document_count,), dtype=bool)
    selected = []
    reads = 0
    probes = 0
    for raw_key in ordered_keys:
        probes += 1
        documents = postings.get(int(raw_key))
        if documents is None:
            continue
        for raw_document in documents:
            reads += 1
            document = int(raw_document)
            if seen[document]:
                continue
            seen[document] = True
            selected.append(document)
            if len(selected) >= budget:
                return np.asarray(selected, dtype=np.int64), (reads, probes)
    return np.asarray(selected, dtype=np.int64), (reads, probes)


def hamming_lookup(bits: int) -> np.ndarray:
    return np.asarray(
        [int(value).bit_count() for value in range(1 << bits)],
        dtype=np.uint8,
    )


def collision_diagnostics(
    query_codes: np.ndarray,
    document_codes: np.ndarray,
    dense_neighbors: np.ndarray,
    *,
    bits: int,
) -> dict[str, Any]:
    lookup = hamming_lookup(bits)
    minimum_distances = []
    for query_index, neighbors in enumerate(dense_neighbors):
        xor = np.bitwise_xor(
            document_codes[neighbors],
            query_codes[query_index][None, :],
        )
        distances = lookup[xor]
        minimum_distances.append(np.min(distances, axis=1))
    rows = np.asarray(minimum_distances)
    output = {}
    for depth in (10, 100, 256):
        values = rows[:, :depth]
        for radius in (0, 1, 2):
            output[f'top{depth}_radius{radius}_coverage'] = float(
                np.mean(values <= radius)
            )
    return output


def save_basis(
    path: Path,
    *,
    hyperplanes: np.ndarray,
    document_codes: np.ndarray,
    doc_ids: Sequence[str],
) -> dict[str, Any]:
    np.savez_compressed(
        path,
        hyperplanes=hyperplanes,
        document_codes=document_codes,
        doc_ids=np.asarray(doc_ids),
    )
    return {
        'path': str(path),
        'bytes': path.stat().st_size,
        'sha256': file_sha256(path),
        'qrels_free': True,
    }


def evaluate_gate(
    *,
    frontier: Mapping[str, Mapping[str, Any]],
    source: Mapping[str, Any],
    document_count: int,
    m1565: Mapping[str, Any],
) -> dict[str, Any]:
    primary = frontier['1256']
    row1000 = frontier['1000']
    route1000 = m1565['frontier']['1000']['centroid']
    integrity = {
        'postings_per_document': source['postings_per_document'] == 16,
        'posting_count': source['postings'] == document_count * 16,
        'max_df': source['max_df_ratio'] <= 0.01,
        'candidate_counts': all(
            abs(
                frontier[str(budget)]['raw_union_ratio_mean']
                - budget / float(document_count)
            ) <= 1.0e-12
            for budget in BUDGETS
        ),
        'mean_read_budget': primary['posting_read_ratio_mean'] <= 0.10,
        'p95_read_budget': primary['posting_read_ratio_p95'] <= 0.30,
        'p95_probe_budget': primary['route_probes_p95'] <= 512.0,
    }
    capacity = {
        'o10': primary['dense_overlap_at_10'] >= 0.98,
        'o100': primary['dense_overlap_at_100'] >= 0.95,
        'o256': primary['dense_overlap_at_256'] >= 0.90,
        'recall': primary['quality']['recall_at_100'] >= 0.72,
        'cub': primary['quality']['candidate_upper_bound'] >= 0.89,
        'route1000_o100_gain': (
            row1000['dense_overlap_at_100']
            - route1000['dense_overlap_at_100']
        ) >= 0.05,
        'route1000_o256_gain': (
            row1000['dense_overlap_at_256']
            - route1000['dense_overlap_at_256']
        ) >= 0.08,
    }
    if not all(integrity.values()):
        decision = 'stop_m1571_integrity_failure'
    elif all(capacity.values()):
        decision = 'authorize_lsh_source_canary_replication'
    else:
        decision = 'stop_single_hop_semantic_posting_sources'
    return {
        'decision': decision,
        'integrity': integrity,
        'capacity': capacity,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1571 Overlapping Cosine-LSH Posting',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Source',
        '',
        '```json',
        json.dumps(payload['source'], indent=2, sort_keys=True),
        '```',
        '',
        '## Frontier',
        '',
        '```json',
        json.dumps(payload['frontier'], indent=2, sort_keys=True),
        '```',
        '',
        '## Gate',
        '',
        '```json',
        json.dumps(payload['gate'], indent=2, sort_keys=True),
        '```',
    ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.time()
    budgets = parse_budgets(args.candidate_budgets)
    if args.datasets != 'fiqa':
        raise ValueError('M1571 is fixed to official FiQA')
    if (
        args.tables != 16
        or args.bits != 12
        or args.probe_radius != 2
        or args.candidate_k != 1000
        or args.seed != 1571
    ):
        raise ValueError('M1571 frozen source configuration changed')
    if file_sha256(args.basis) != args.basis_sha256:
        raise ValueError('M1571 route basis SHA-256 mismatch')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task = init_clearml(args)

    basis = np.load(args.basis, allow_pickle=False)
    doc_matrix = basis['doc_matrix'].astype(np.float32, copy=False)
    query_matrix = basis['query_matrix'].astype(np.float32, copy=False)
    doc_ids = [str(value) for value in basis['doc_ids'].tolist()]
    query_ids = [str(value) for value in basis['query_ids'].tolist()]

    log('constructing random-hyperplane tables')
    hyperplanes = random_hyperplanes(
        tables=args.tables,
        dimensions=doc_matrix.shape[1],
        bits=args.bits,
        seed=args.seed,
    )
    document_codes = hash_codes(doc_matrix, hyperplanes)
    query_codes = hash_codes(query_matrix, hyperplanes)
    postings, source_stats = build_postings(
        document_codes,
        bits=args.bits,
    )
    lsh_basis = save_basis(
        args.output_dir / 'lsh_basis.npz',
        hyperplanes=hyperplanes,
        document_codes=document_codes,
        doc_ids=doc_ids,
    )

    dense_rows = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    id_to_document = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    dense_neighbors = np.asarray(
        [
            [id_to_document[doc_id] for doc_id in row]
            for row in dense_rows
        ],
        dtype=np.int64,
    )
    source_stats['collision'] = collision_diagnostics(
        query_codes,
        document_codes,
        dense_neighbors,
        bits=args.bits,
    )

    candidates = {str(budget): [] for budget in budgets}
    costs = {str(budget): [] for budget in budgets}
    log('probing overlapping posting buckets')
    for query in query_matrix:
        ordered_keys, _projections = query_probes(
            query,
            hyperplanes,
            radius=args.probe_radius,
        )
        for budget in budgets:
            row, cost = take_buckets(
                postings,
                ordered_keys,
                document_count=len(doc_ids),
                budget=budget,
            )
            candidates[str(budget)].append(row)
            costs[str(budget)].append(cost)

    candidate_surface = save_surface(
        args.output_dir / 'candidate_surface.npz',
        candidates,
    )
    qrels, qrels_identity = load_matching_qrels(
        args.reference_root / 'fiqa' / 'quality_qrels.json',
        dataset='fiqa',
        query_ids=query_ids,
        doc_ids=doc_ids,
    )
    score_matrix = query_matrix @ doc_matrix.T
    all_queries = np.arange(len(query_ids), dtype=np.int64)
    frontier = {
        str(budget): evaluate_candidates(
            candidates[str(budget)],
            costs[str(budget)],
            all_queries,
            score_matrix=score_matrix,
            dense_rows=dense_rows,
            query_ids=query_ids,
            doc_ids=doc_ids,
            qrels=qrels,
            candidate_k=args.candidate_k,
        )
        for budget in budgets
    }

    m1565 = json.loads(args.m1565_summary.read_text(encoding='utf-8'))
    gate = evaluate_gate(
        frontier=frontier,
        source=source_stats,
        document_count=len(doc_ids),
        m1565=m1565,
    )
    payload = {
        'schema': SCHEMA,
        'decision': gate['decision'],
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'dataset': {
            'dataset': 'fiqa',
            'documents': len(doc_ids),
            'queries': len(query_ids),
            'qrel_queries': len(qrels),
            'qrels_identity': qrels_identity,
        },
        'source': source_stats,
        'basis': lsh_basis,
        'candidate_surface': candidate_surface,
        'frontier': frontier,
        'm1565_reference': {
            'route1000': m1565['frontier']['1000']['centroid'],
            'exact_dense': m1565['exact_dense'],
        },
        'gate': gate,
    }
    summary_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    if task is not None:
        logger = task.get_logger()
        for budget in budgets:
            row = frontier[str(budget)]
            logger.report_scalar(
                'dense_overlap_at_100',
                f'budget_{budget}',
                iteration=0,
                value=row['dense_overlap_at_100'],
            )
            logger.report_scalar(
                'dense_overlap_at_256',
                f'budget_{budget}',
                iteration=0,
                value=row['dense_overlap_at_256'],
            )
        task.upload_artifact('summary', artifact_object=summary_path)
        task.upload_artifact('basis', artifact_object=args.output_dir / 'lsh_basis.npz')
        task.upload_artifact(
            'candidate_surface',
            artifact_object=args.output_dir / 'candidate_surface.npz',
        )
        task.close()
    log(f"decision={payload['decision']}")
    log(f'wrote {summary_path}')


if __name__ == '__main__':
    main()
