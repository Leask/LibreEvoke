#!/usr/bin/env python3
"""Audit bounded multi-hit accumulation over the frozen M1571 source."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from audit_m1566_hi2_unified_source import file_sha256, save_surface
from audit_m1568_document_term_admission import evaluate_candidates
from audit_m1571_overlapping_lsh_posting import (
    build_postings,
    query_probes,
)
from research_sae_m1540_latent_terms_reproduction import init_clearml
from research_sae_m1541_pooled_dense_posting_capacity import dense_rankings
from research_sae_m1563_soar_spilled_route import load_matching_qrels


SCHEMA = 'm1572_bounded_multihit_controller_v1'
M1571_BASIS_SHA256 = (
    'f595bee2391268741a189e8cd924c3b558c8d62b33e72e2110daceedb23db340'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense-basis', type=Path, required=True)
    parser.add_argument('--dense-basis-sha256', required=True)
    parser.add_argument('--lsh-basis', type=Path, required=True)
    parser.add_argument('--m1565-summary', type=Path, required=True)
    parser.add_argument('--m1571-summary', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa')
    parser.add_argument('--read-ratio', type=float, default=0.30)
    parser.add_argument('--candidate-budget', type=int, default=1256)
    parser.add_argument('--probe-radius', type=int, default=2)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--clearml-project', default='II42/M1572')
    parser.add_argument(
        '--clearml-task',
        default='m1572a-bounded-multihit-controller',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1572] {message}', flush=True)


def probe_rows(
    query: np.ndarray,
    hyperplanes: np.ndarray,
    *,
    radius: int,
) -> list[tuple[float, int, int, int]]:
    if radius != 2:
        raise ValueError('M1572 probe radius must remain 2')
    tables = hyperplanes.shape[0]
    bits = hyperplanes.shape[2]
    buckets = 1 << bits
    rows = []
    for table in range(tables):
        values = query @ hyperplanes[table]
        code = 0
        for bit, value in enumerate(values.tolist()):
            code |= int(value >= 0.0) << bit
        rows.append((0.0, 0, table, table * buckets + code))
        margins = np.abs(values)
        for bit in range(bits):
            rows.append((
                float(margins[bit]),
                1,
                table,
                table * buckets + (code ^ (1 << bit)),
            ))
        for first, second in itertools.combinations(range(bits), 2):
            rows.append((
                float(margins[first] + margins[second]),
                2,
                table,
                table * buckets + (code ^ (1 << first) ^ (1 << second)),
            ))
    rows.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    expected, _projections = query_probes(
        query,
        hyperplanes,
        radius=radius,
    )
    if [row[3] for row in rows] != expected:
        raise ValueError('M1572 probe order diverges from M1571')
    return rows


def accumulate_candidates(
    postings: Mapping[int, np.ndarray],
    probes: Sequence[tuple[float, int, int, int]],
    *,
    document_count: int,
    read_budget: int,
    candidate_budget: int,
    tables: int,
) -> tuple[np.ndarray, tuple[int, int], dict[str, Any]]:
    counts = np.zeros((document_count,), dtype=np.uint8)
    costs = np.zeros((document_count,), dtype=np.float32)
    first = np.full((document_count,), len(probes), dtype=np.int32)
    seen = []
    reads = 0
    used_probes = 0
    for probe_rank, (cost, _radius, _table, key) in enumerate(probes):
        used_probes += 1
        documents = postings.get(int(key))
        if documents is None:
            continue
        for raw_document in documents:
            if reads >= read_budget:
                break
            reads += 1
            document = int(raw_document)
            if counts[document] == 0:
                seen.append(document)
                first[document] = probe_rank
            counts[document] += 1
            costs[document] += float(cost)
        if reads >= read_budget:
            break
    documents = np.asarray(seen, dtype=np.int64)
    if documents.size < candidate_budget:
        return documents, (reads, used_probes), {
            'observed_documents': int(documents.size),
            'maximum_collision_count': int(counts.max(initial=0)),
        }
    mean_cost = costs[documents] / np.maximum(counts[documents], 1)
    order = np.lexsort((
        documents,
        first[documents],
        mean_cost,
        -counts[documents].astype(np.int16),
    ))
    selected = documents[order[:candidate_budget]]
    selected_counts = counts[selected].astype(np.float64)
    diagnostics = {
        'observed_documents': int(documents.size),
        'observed_document_ratio': float(documents.size / document_count),
        'maximum_collision_count': int(counts.max(initial=0)),
        'selected_collision_mean': float(np.mean(selected_counts)),
        'selected_collision_p95': float(np.percentile(selected_counts, 95)),
        'selected_collision_min': int(np.min(selected_counts)),
        'table_count_valid': int(counts.max(initial=0)) <= tables,
    }
    return selected, (reads, used_probes), diagnostics


def mean_diagnostics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if isinstance(values[0], bool):
            output[key] = all(values)
        elif isinstance(values[0], (int, float)):
            output[key] = float(np.mean(values))
    return output


def evaluate_gate(
    *,
    result: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    read_budget: int,
    document_count: int,
    m1565: Mapping[str, Any],
) -> dict[str, Any]:
    route1000 = m1565['frontier']['1000']['centroid']
    integrity = {
        'candidate_count': abs(
            result['raw_union_ratio_mean'] - 1256.0 / document_count
        ) <= 1.0e-12,
        'read_budget': result['posting_read_ratio_p95'] <= (
            read_budget / document_count + 1.0e-12
        ),
        'table_count': diagnostics['table_count_valid'],
    }
    capacity = {
        'o10': result['dense_overlap_at_10'] >= 0.98,
        'o100': result['dense_overlap_at_100'] >= 0.95,
        'o256': result['dense_overlap_at_256'] >= 0.90,
        'recall': result['quality']['recall_at_100'] >= 0.72,
        'cub': result['quality']['candidate_upper_bound'] >= 0.89,
        'route1000_o100_gain': (
            result['dense_overlap_at_100']
            - route1000['dense_overlap_at_100']
        ) >= 0.05,
        'route1000_o256_gain': (
            result['dense_overlap_at_256']
            - route1000['dense_overlap_at_256']
        ) >= 0.08,
    }
    if not all(integrity.values()):
        decision = 'stop_m1572_integrity_failure'
    elif all(capacity.values()):
        decision = 'authorize_multihit_controller_canary_replication'
    else:
        decision = 'stop_lsh_and_single_hop_semantic_sources'
    return {
        'decision': decision,
        'integrity': integrity,
        'capacity': capacity,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1572 Bounded Multi-Hit Controller',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Result',
        '',
        '```json',
        json.dumps(payload['result'], indent=2, sort_keys=True),
        '```',
        '',
        '## Diagnostics',
        '',
        '```json',
        json.dumps(payload['diagnostics'], indent=2, sort_keys=True),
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
    if args.datasets != 'fiqa':
        raise ValueError('M1572 is fixed to official FiQA')
    if (
        args.read_ratio != 0.30
        or args.candidate_budget != 1256
        or args.probe_radius != 2
        or args.candidate_k != 1000
    ):
        raise ValueError('M1572 frozen controller configuration changed')
    if file_sha256(args.dense_basis) != args.dense_basis_sha256:
        raise ValueError('M1572 dense basis SHA-256 mismatch')
    if file_sha256(args.lsh_basis) != M1571_BASIS_SHA256:
        raise ValueError('M1572 LSH basis SHA-256 mismatch')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task = init_clearml(args)

    dense_basis = np.load(args.dense_basis, allow_pickle=False)
    doc_matrix = dense_basis['doc_matrix'].astype(np.float32, copy=False)
    query_matrix = dense_basis['query_matrix'].astype(np.float32, copy=False)
    doc_ids = [str(value) for value in dense_basis['doc_ids'].tolist()]
    query_ids = [str(value) for value in dense_basis['query_ids'].tolist()]
    lsh_basis = np.load(args.lsh_basis, allow_pickle=False)
    hyperplanes = lsh_basis['hyperplanes'].astype(np.float32, copy=False)
    document_codes = lsh_basis['document_codes'].astype(np.uint16, copy=False)
    if [str(value) for value in lsh_basis['doc_ids'].tolist()] != doc_ids:
        raise ValueError('M1572 LSH and dense document IDs differ')
    tables = hyperplanes.shape[0]
    bits = hyperplanes.shape[2]
    postings, source_stats = build_postings(document_codes, bits=bits)
    read_budget = int(math.floor(args.read_ratio * len(doc_ids)))

    candidates = []
    costs = []
    diagnostic_rows = []
    log(f'accumulating at fixed reads={read_budget}')
    for query in query_matrix:
        probes = probe_rows(query, hyperplanes, radius=args.probe_radius)
        row, cost, diagnostics = accumulate_candidates(
            postings,
            probes,
            document_count=len(doc_ids),
            read_budget=read_budget,
            candidate_budget=args.candidate_budget,
            tables=tables,
        )
        candidates.append(row)
        costs.append(cost)
        diagnostic_rows.append(diagnostics)
    candidate_surface = save_surface(
        args.output_dir / 'candidate_surface.npz',
        {'multihit': candidates},
    )

    dense_rows = dense_rankings(
        doc_matrix,
        query_matrix,
        doc_ids,
        limit=args.candidate_k,
    )
    qrels, qrels_identity = load_matching_qrels(
        args.reference_root / 'fiqa' / 'quality_qrels.json',
        dataset='fiqa',
        query_ids=query_ids,
        doc_ids=doc_ids,
    )
    result = evaluate_candidates(
        candidates,
        costs,
        np.arange(len(query_ids), dtype=np.int64),
        score_matrix=query_matrix @ doc_matrix.T,
        dense_rows=dense_rows,
        query_ids=query_ids,
        doc_ids=doc_ids,
        qrels=qrels,
        candidate_k=args.candidate_k,
    )
    diagnostics = mean_diagnostics(diagnostic_rows)
    m1565 = json.loads(args.m1565_summary.read_text(encoding='utf-8'))
    m1571 = json.loads(args.m1571_summary.read_text(encoding='utf-8'))
    gate = evaluate_gate(
        result=result,
        diagnostics=diagnostics,
        read_budget=read_budget,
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
        'lineage': {
            'm1571_basis_sha256': M1571_BASIS_SHA256,
            'm1571_decision': m1571['decision'],
        },
        'candidate_surface': candidate_surface,
        'read_budget': read_budget,
        'result': result,
        'diagnostics': diagnostics,
        'references': {
            'm1565_route1000': m1565['frontier']['1000']['centroid'],
            'm1571_first_hit_1256': m1571['frontier']['1256'],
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
        logger.report_scalar(
            'dense_overlap',
            'o100',
            iteration=0,
            value=result['dense_overlap_at_100'],
        )
        logger.report_scalar(
            'dense_overlap',
            'o256',
            iteration=0,
            value=result['dense_overlap_at_256'],
        )
        task.upload_artifact('summary', artifact_object=summary_path)
        task.upload_artifact(
            'candidate_surface',
            artifact_object=args.output_dir / 'candidate_surface.npz',
        )
        task.close()
    log(f"decision={payload['decision']}")
    log(f'wrote {summary_path}')


if __name__ == '__main__':
    main()
