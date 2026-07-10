#!/usr/bin/env python3
"""M1501 free-factor capacity gate for the anchored residual route.

The script consumes the lineage-safe M1500 pair teacher, builds a sparse
query-document penalty field, and asks whether it is compressible before any
text encoder is trained.  All retrieval metrics are replayed against complete
local shared-corpus atom tables with the exact native atom-id join scorer.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Iterable

import numpy as np
import psycopg
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1500_sparse_bilinear_teacher_contract import atom_map
from audit_m1500_sparse_bilinear_teacher_contract import load_query_atoms
from audit_m1500_sparse_bilinear_teacher_contract import parse_csv
from audit_m1500_sparse_bilinear_teacher_contract import read_jsonl
from audit_m1500_sparse_bilinear_teacher_contract import safe_dataset
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_TEACHER = Path(
    'runs/m1500_sparse_bilinear_teacher_contract_v1/teacher_pairs.jsonl'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1501_sparse_bilinear_factorability_v1')
DEFAULT_ANCHOR_SCHEMA = 'ii42_p1_shared15'
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


@dataclass
class DatasetSurface:
    dataset: str
    doc_ids: list[str]
    doc_index: dict[str, int]
    postings: dict[int, tuple[np.ndarray, np.ndarray]]
    qrels: dict[str, dict[str, float]]


@dataclass
class QuerySurface:
    anchor_scores: np.ndarray
    anchor_touched: np.ndarray
    anchor_touches: int
    baseline_docs: list[str]
    dataset: str
    query_id: str
    qrels: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the M1501 sparse bilinear factorability gate.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--anchor-schema', default=DEFAULT_ANCHOR_SCHEMA)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--teacher-pairs', type=Path,
                        default=DEFAULT_TEACHER)
    parser.add_argument('--output-root', type=Path,
                        default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--ranks', default='8,16,32,64')
    parser.add_argument('--topks', default='4,8,16')
    parser.add_argument('--scale-multipliers', default='0.25,0.5,1,2,4')
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def mean(values: Iterable[float]) -> float:
    rows = list(values)
    return sum(rows) / len(rows) if rows else 0.0


def numeric_csv(value: str, cast: type[int] | type[float]) -> list[Any]:
    rows = [cast(item) for item in parse_csv(value)]
    if not rows:
        raise ValueError('numeric list must not be empty')
    return rows


def query_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['dataset']), str(row['query_id'])


def doc_key(dataset: str, doc_id: str) -> tuple[str, str]:
    return dataset, doc_id


def build_penalty_field(
    rows: list[dict[str, Any]],
) -> tuple[
    np.ndarray,
    list[tuple[str, str]],
    list[tuple[str, str]],
    dict[str, Any],
]:
    queries = sorted({query_key(row) for row in rows})
    docs = sorted({
        doc_key(str(row['dataset']), str(doc_id))
        for row in rows
        for doc_id in (row['pos_doc_id'], row['neg_doc_id'])
    })
    q_index = {key: index for index, key in enumerate(queries)}
    d_index = {key: index for index, key in enumerate(docs)}
    field = np.zeros((len(queries), len(docs)), dtype=np.float64)
    role_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        role = str(row['role'])
        role_counts[role] += 1
        if role != 'target_gain':
            continue
        dataset = str(row['dataset'])
        qi = q_index[query_key(row)]
        pos = d_index[doc_key(dataset, str(row['pos_doc_id']))]
        neg = d_index[doc_key(dataset, str(row['neg_doc_id']))]
        weight = float(row['pair_weight_query_normalized'])
        field[qi, neg] += 0.5 * weight
        field[qi, pos] -= 0.5 * weight
    nonzero = np.abs(field) > 1.0e-15
    return field, queries, docs, {
        'doc_count': len(docs),
        'nonzero_count': int(np.count_nonzero(nonzero)),
        'query_count': len(queries),
        'role_counts': dict(role_counts),
        'zero_query_count': int(np.sum(~np.any(nonzero, axis=1))),
    }


def factorize(
    field: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.linalg.svd(field, full_matrices=False)


def dense_factors(
    u: np.ndarray,
    singular: np.ndarray,
    vt: np.ndarray,
    *,
    rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    rank = min(rank, singular.shape[0])
    root = np.sqrt(np.maximum(singular[:rank], 0.0))
    query = u[:, :rank] * root[None, :]
    document = vt[:rank, :].T * root[None, :]
    return query, document


def topk_rows(values: np.ndarray, topk: int) -> np.ndarray:
    if topk <= 0:
        return np.zeros_like(values)
    if topk >= values.shape[1]:
        return values.copy()
    out = np.zeros_like(values)
    selected = np.argpartition(
        np.abs(values),
        -topk,
        axis=1,
    )[:, -topk:]
    row_ids = np.arange(values.shape[0])[:, None]
    out[row_ids, selected] = values[row_ids, selected]
    return out


def refit_global_scale(
    target: np.ndarray,
    query: np.ndarray,
    document: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    predicted = query @ document.T
    # Explicit Frobenius products avoid a Python 3.14/Accelerate temporary
    # reduction issue observed on the full 118 x 7443 audit matrix.
    denominator = float(np.einsum(
        'ij,ij->',
        predicted,
        predicted,
        optimize=False,
    ))
    if denominator <= 1.0e-18:
        return query, document, 0.0
    numerator = float(np.einsum(
        'ij,ij->',
        target,
        predicted,
        optimize=False,
    ))
    scale = max(numerator / denominator, 0.0)
    root = math.sqrt(scale)
    return query * root, document * root, scale


def singular_spectrum(singular: np.ndarray) -> dict[str, Any]:
    energy = singular * singular
    total = float(np.sum(energy))
    cumulative = np.cumsum(energy) / total if total > 0.0 else energy
    ranks = (1, 2, 4, 8, 16, 32, 64)
    return {
        'cumulative_energy': {
            str(rank): float(cumulative[min(rank, len(cumulative)) - 1])
            for rank in ranks
            if cumulative.size
        },
        'effective_rank_90': next(
            (
                index + 1
                for index, value in enumerate(cumulative)
                if value >= 0.90
            ),
            int(len(cumulative)),
        ),
        'effective_rank_95': next(
            (
                index + 1
                for index, value in enumerate(cumulative)
                if value >= 0.95
            ),
            int(len(cumulative)),
        ),
        'singular_values': singular.tolist(),
    }


def load_dataset_surface(
    conn: psycopg.Connection[Any],
    *,
    anchor_schema: str,
    base_schema: str,
    dataset: str,
) -> DatasetSurface:
    table = f'{safe_dataset(dataset)}_p1_a000_atoms'
    rows = conn.execute(
        sql.SQL("""
            SELECT doc_id, atom_ids, atom_impacts
            FROM {}.{}
            ORDER BY doc_id
        """).format(
            sql.Identifier(anchor_schema),
            sql.Identifier(table),
        ),
    ).fetchall()
    doc_ids = [str(row[0]) for row in rows]
    posting_docs: dict[int, list[int]] = defaultdict(list)
    posting_impacts: dict[int, list[float]] = defaultdict(list)
    for doc_ord, (_doc_id, atom_ids, atom_impacts) in enumerate(rows):
        for atom_id, impact in atom_map(atom_ids, atom_impacts).items():
            posting_docs[atom_id].append(doc_ord)
            posting_impacts[atom_id].append(impact)
    postings = {
        atom_id: (
            np.asarray(posting_docs[atom_id], dtype=np.int64),
            np.asarray(posting_impacts[atom_id], dtype=np.float64),
        )
        for atom_id in posting_docs
    }
    return DatasetSurface(
        dataset=dataset,
        doc_ids=doc_ids,
        doc_index={doc_id: index for index, doc_id in enumerate(doc_ids)},
        postings=postings,
        qrels=load_qrels(conn, schema=base_schema, dataset=dataset),
    )


def anchor_scores(
    surface: DatasetSurface,
    query_atoms: dict[int, float],
) -> tuple[np.ndarray, np.ndarray, int]:
    scores = np.zeros(len(surface.doc_ids), dtype=np.float64)
    touched = np.zeros(len(surface.doc_ids), dtype=bool)
    posting_touches = 0
    for atom_id, query_impact in query_atoms.items():
        posting = surface.postings.get(atom_id)
        if posting is None:
            continue
        doc_ords, doc_impacts = posting
        scores[doc_ords] += query_impact * doc_impacts
        touched[doc_ords] = True
        posting_touches += int(doc_ords.size)
    return scores, touched, posting_touches


def rank_docs(
    doc_ids: list[str],
    scores: np.ndarray,
    candidate_mask: np.ndarray,
    *,
    candidate_k: int,
) -> list[str]:
    candidates = np.flatnonzero(candidate_mask)
    if candidates.size == 0:
        return []
    candidate_scores = scores[candidates]
    if candidates.size > candidate_k:
        selected = np.argpartition(
            -candidate_scores,
            candidate_k - 1,
        )[:candidate_k]
        candidates = candidates[selected]
        candidate_scores = candidate_scores[selected]
    order = sorted(
        range(candidates.size),
        key=lambda index: (
            -float(candidate_scores[index]),
            doc_ids[int(candidates[index])],
        ),
    )
    return [doc_ids[int(candidates[index])] for index in order]


def prepare_query_surfaces(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    query_keys: list[tuple[str, str]],
) -> tuple[
    dict[str, DatasetSurface],
    dict[tuple[str, str], QuerySurface],
]:
    datasets = sorted({dataset for dataset, _query_id in query_keys})
    surfaces = {
        dataset: load_dataset_surface(
            conn,
            anchor_schema=args.anchor_schema,
            base_schema=args.base_schema,
            dataset=dataset,
        )
        for dataset in datasets
    }
    query_surfaces = {}
    for dataset in datasets:
        needed = {
            query_id
            for query_dataset, query_id in query_keys
            if query_dataset == dataset
        }
        query_path = (
            args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
        )
        query_atoms, lineage = load_query_atoms(
            query_path,
            dataset=dataset,
            needed_ids=needed,
        )
        if not lineage['canonical']:
            raise ValueError(f'non-canonical query lineage: {dataset}')
        surface = surfaces[dataset]
        for query_id in sorted(needed):
            if query_id not in query_atoms:
                raise ValueError(f'missing query atoms: {dataset}:{query_id}')
            scores, touched, touches = anchor_scores(
                surface,
                query_atoms[query_id],
            )
            baseline_docs = rank_docs(
                surface.doc_ids,
                scores,
                touched,
                candidate_k=args.candidate_k,
            )
            query_surfaces[(dataset, query_id)] = QuerySurface(
                anchor_scores=scores,
                anchor_touched=touched,
                anchor_touches=touches,
                baseline_docs=baseline_docs,
                dataset=dataset,
                query_id=query_id,
                qrels=surface.qrels.get(query_id, {}),
            )
    return surfaces, query_surfaces


def query_metrics(
    ranked_docs: list[str],
    *,
    baseline_docs: list[str],
    candidate_k: int,
    qrels: dict[str, float],
) -> dict[str, float]:
    metrics = metrics_for_query(
        ranked_docs,
        qrels,
        candidate_k=candidate_k,
    )
    left = set(ranked_docs[:100])
    right = set(baseline_docs[:100])
    denominator = max(len(right), 1)
    metrics['dense_overlap_at_100'] = len(left & right) / denominator
    return metrics


def summarize_query_rows(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row['dataset'])].append(row)
    dataset_rows = {}
    for dataset, group in sorted(by_dataset.items()):
        dataset_rows[dataset] = {
            key: mean(float(row['metrics'][key]) for row in group)
            for key in (*METRIC_KEYS, 'dense_overlap_at_100')
        } | {
            'query_count': len(group),
        }
    macro = {
        key: mean(float(row[key]) for row in dataset_rows.values())
        for key in (*METRIC_KEYS, 'dense_overlap_at_100')
    } | {
        'dataset_count': len(dataset_rows),
        'query_count': len(rows),
    }
    return {'by_dataset': dataset_rows, 'macro': macro}


def delta_metrics(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate['macro'][key]) - float(baseline['macro'][key])
        for key in (*METRIC_KEYS, 'dense_overlap_at_100')
    }


def metric_utility(metrics: dict[str, float]) -> float:
    return (
        5.0 * float(metrics['recall_at_100'])
        + 3.0 * float(metrics['map_at_100'])
        + 2.0 * float(metrics['ndcg_at_10'])
        + 2.0 * float(metrics['mrr_at_20'])
        + float(metrics['candidate_upper_bound'])
    )


def macro_nonnegative(delta: dict[str, float]) -> bool:
    return all(delta[key] >= -1.0e-12 for key in METRIC_KEYS)


def factor_touch_stats(
    query: np.ndarray,
    document: np.ndarray,
    *,
    docs: list[tuple[str, str]],
    query_keys: list[tuple[str, str]],
    surfaces: dict[str, DatasetSurface],
    query_surfaces: dict[tuple[str, str], QuerySurface],
) -> dict[str, Any]:
    docs_by_dataset: dict[str, list[int]] = defaultdict(list)
    for index, (dataset, _doc_id) in enumerate(docs):
        docs_by_dataset[dataset].append(index)
    ratios = []
    fractions = []
    residual_touches = []
    for qi, key in enumerate(query_keys):
        dataset = key[0]
        active = np.flatnonzero(np.abs(query[qi]) > 1.0e-15)
        dataset_doc_indices = np.asarray(
            docs_by_dataset[dataset],
            dtype=np.int64,
        )
        if active.size == 0 or dataset_doc_indices.size == 0:
            touches = 0
            touched_count = 0
        else:
            local = np.abs(document[dataset_doc_indices][:, active]) > 1.0e-15
            touches = int(np.count_nonzero(local))
            touched_count = int(np.count_nonzero(np.any(local, axis=1)))
        anchor = max(query_surfaces[key].anchor_touches, 1)
        ratios.append(touches / anchor)
        fractions.append(touched_count / len(surfaces[dataset].doc_ids))
        residual_touches.append(touches)
    return {
        'added_touch_ratio_mean': mean(ratios),
        'added_touch_ratio_max': max(ratios, default=0.0),
        'doc_active_mean': mean(
            float(np.count_nonzero(np.abs(row) > 1.0e-15))
            for row in document
        ),
        'query_active_mean': mean(
            float(np.count_nonzero(np.abs(row) > 1.0e-15))
            for row in query
        ),
        'residual_touches_mean': mean(residual_touches),
        'touched_doc_fraction_mean': mean(fractions),
        'touched_doc_fraction_max': max(fractions, default=0.0),
    }


def direct_touch_stats(
    field: np.ndarray,
    *,
    docs: list[tuple[str, str]],
    query_keys: list[tuple[str, str]],
    surfaces: dict[str, DatasetSurface],
    query_surfaces: dict[tuple[str, str], QuerySurface],
) -> dict[str, Any]:
    docs_by_dataset: dict[str, list[int]] = defaultdict(list)
    for index, (dataset, _doc_id) in enumerate(docs):
        docs_by_dataset[dataset].append(index)
    ratios = []
    fractions = []
    touches_rows = []
    for qi, key in enumerate(query_keys):
        indices = np.asarray(docs_by_dataset[key[0]], dtype=np.int64)
        touched = np.abs(field[qi, indices]) > 1.0e-15
        count = int(np.count_nonzero(touched))
        anchor = max(query_surfaces[key].anchor_touches, 1)
        ratios.append(count / anchor)
        fractions.append(count / len(surfaces[key[0]].doc_ids))
        touches_rows.append(count)
    return {
        'added_touch_ratio_mean': mean(ratios),
        'added_touch_ratio_max': max(ratios, default=0.0),
        'doc_active_mean': 0.0,
        'query_active_mean': 1.0,
        'residual_touches_mean': mean(touches_rows),
        'touched_doc_fraction_mean': mean(fractions),
        'touched_doc_fraction_max': max(fractions, default=0.0),
    }


def evaluate_penalty(
    penalty: np.ndarray,
    touched_field: np.ndarray,
    *,
    baseline: dict[str, Any],
    candidate_k: int,
    docs: list[tuple[str, str]],
    lambdas: list[float],
    query_keys: list[tuple[str, str]],
    query_surfaces: dict[tuple[str, str], QuerySurface],
    surfaces: dict[str, DatasetSurface],
) -> dict[str, Any]:
    global_doc_index = {key: index for index, key in enumerate(docs)}
    dataset_global_indices = {
        dataset: np.asarray([
            global_doc_index.get((dataset, doc_id), -1)
            for doc_id in surface.doc_ids
        ], dtype=np.int64)
        for dataset, surface in surfaces.items()
    }
    evaluations = []
    for lambda_value in lambdas:
        rows = []
        for qi, key in enumerate(query_keys):
            surface = surfaces[key[0]]
            query_surface = query_surfaces[key]
            local_penalty = np.zeros(len(surface.doc_ids), dtype=np.float64)
            local_touched = np.zeros(len(surface.doc_ids), dtype=bool)
            global_indices = dataset_global_indices[key[0]]
            valid = global_indices >= 0
            local_penalty[valid] = penalty[qi, global_indices[valid]]
            local_touched[valid] = touched_field[qi, global_indices[valid]]
            final_scores = (
                query_surface.anchor_scores - lambda_value * local_penalty
            )
            candidate_mask = query_surface.anchor_touched | local_touched
            ranked = rank_docs(
                surface.doc_ids,
                final_scores,
                candidate_mask,
                candidate_k=candidate_k,
            )
            rows.append({
                'dataset': key[0],
                'metrics': query_metrics(
                    ranked,
                    baseline_docs=query_surface.baseline_docs,
                    candidate_k=candidate_k,
                    qrels=query_surface.qrels,
                ),
                'query_id': key[1],
            })
        summary = summarize_query_rows(rows)
        delta = delta_metrics(baseline, summary)
        evaluations.append({
            'delta': delta,
            'lambda': lambda_value,
            'macro_nonnegative': macro_nonnegative(delta),
            'summary': summary,
            'utility_delta': metric_utility(delta),
        })
    feasible = [row for row in evaluations if row['macro_nonnegative']]
    candidates = feasible or evaluations
    selected = max(candidates, key=lambda row: row['utility_delta'])
    return {
        'evaluations': evaluations,
        'selected': selected,
        'selected_is_macro_nonnegative': bool(feasible),
    }


def baseline_summary(
    *,
    candidate_k: int,
    query_keys: list[tuple[str, str]],
    query_surfaces: dict[tuple[str, str], QuerySurface],
) -> dict[str, Any]:
    rows = []
    for key in query_keys:
        surface = query_surfaces[key]
        rows.append({
            'dataset': key[0],
            'metrics': query_metrics(
                surface.baseline_docs,
                baseline_docs=surface.baseline_docs,
                candidate_k=candidate_k,
                qrels=surface.qrels,
            ),
            'query_id': key[1],
        })
    return summarize_query_rows(rows)


def method_row(
    *,
    baseline: dict[str, Any],
    candidate_k: int,
    docs: list[tuple[str, str]],
    lambdas: list[float],
    method: str,
    penalty: np.ndarray,
    query_keys: list[tuple[str, str]],
    query_surfaces: dict[tuple[str, str], QuerySurface],
    surfaces: dict[str, DatasetSurface],
    touch_stats: dict[str, Any],
    touched_field: np.ndarray,
    rank: int | None = None,
    topk: int | None = None,
) -> dict[str, Any]:
    evaluation = evaluate_penalty(
        penalty,
        touched_field,
        baseline=baseline,
        candidate_k=candidate_k,
        docs=docs,
        lambdas=lambdas,
        query_keys=query_keys,
        query_surfaces=query_surfaces,
        surfaces=surfaces,
    )
    return {
        'method': method,
        'rank': rank,
        'topk': topk,
        'touch_stats': touch_stats,
        **evaluation,
    }


def select_gate(
    methods: list[dict[str, Any]],
    *,
    oracle_utility: float,
) -> dict[str, Any]:
    one_sided = [
        float(row['selected']['utility_delta'])
        for row in methods
        if row['method'] in ('query_only_bias', 'document_only_bias')
    ]
    best_one_sided = max(one_sided, default=0.0)
    one_sided_retention = (
        best_one_sided / oracle_utility if oracle_utility > 0.0 else 0.0
    )
    sparse = []
    for row in methods:
        if row['method'] != 'sparse_bilinear':
            continue
        if int(row['rank'] or 0) > 32 or int(row['topk'] or 0) > 16:
            continue
        utility = float(row['selected']['utility_delta'])
        retention = utility / oracle_utility if oracle_utility > 0.0 else 0.0
        touch = row['touch_stats']
        checks = {
            'macro_nonnegative': bool(
                row['selected_is_macro_nonnegative']
            ),
            'joint_interaction_needed': one_sided_retention < 0.75,
            'oracle_retention': retention >= 0.75,
            'posting_touches': (
                float(touch['added_touch_ratio_mean']) <= 0.50
            ),
            'touched_docs': (
                float(touch['touched_doc_fraction_mean']) <= 0.35
            ),
        }
        sparse.append({
            'checks': checks,
            'method': row,
            'passed': all(checks.values()),
            'retention': retention,
        })
    passing = [row for row in sparse if row['passed']]
    if passing:
        selected = min(
            passing,
            key=lambda row: (
                int(row['method']['rank']),
                int(row['method']['topk']),
                row['method']['touch_stats']['added_touch_ratio_mean'],
                -row['retention'],
            ),
        )
    else:
        selected = max(
            sparse,
            key=lambda row: (
                row['retention'],
                row['method']['selected']['utility_delta'],
            ),
            default=None,
        )
    return {
        'candidate_count': len(sparse),
        'decision': 'proceed_to_m1502' if passing else 'stop_before_m1502',
        'one_sided_retention': one_sided_retention,
        'passed': bool(passing),
        'passing_count': len(passing),
        'selected': None if selected is None else {
            'checks': selected['checks'],
            'lambda': selected['method']['selected']['lambda'],
            'rank': selected['method']['rank'],
            'retention': selected['retention'],
            'topk': selected['method']['topk'],
            'utility_delta': selected['method']['selected']['utility_delta'],
        },
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    lines = [
        '# M1501 Sparse Bilinear Factorability',
        '',
        f'- Decision: `{payload["gate"]["decision"]}`',
        f'- Queries: `{payload["field"]["query_count"]}`',
        f'- Documents in teacher field: `{payload["field"]["doc_count"]}`',
        f'- Effective rank at 90% energy: '
        f'`{payload["spectrum"]["effective_rank_90"]}`',
        f'- Lambda base: `{payload["lambda_base"]:.8f}`',
        '',
        '## Baseline',
        '',
        '| Recall | MAP | NDCG | MRR | CUB | O@100 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
        f'| {baseline["recall_at_100"]:.6f} | '
        f'{baseline["map_at_100"]:.6f} | '
        f'{baseline["ndcg_at_10"]:.6f} | '
        f'{baseline["mrr_at_20"]:.6f} | '
        f'{baseline["candidate_upper_bound"]:.6f} | '
        f'{baseline["dense_overlap_at_100"]:.6f} |',
        '',
        '## Capacity Matrix',
        '',
        '| Method | Rank | TopK | Lambda | dRecall | dMAP | dNDCG | dMRR | dCUB | dO100 | Utility | TouchRatio | TouchedDocs |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['methods']:
        selected = row['selected']
        delta = selected['delta']
        touch = row['touch_stats']
        lines.append(
            f'| `{row["method"]}` | {row["rank"] or "-"} | '
            f'{row["topk"] or "-"} | {selected["lambda"]:.6f} | '
            f'{delta["recall_at_100"]:+.6f} | '
            f'{delta["map_at_100"]:+.6f} | '
            f'{delta["ndcg_at_10"]:+.6f} | '
            f'{delta["mrr_at_20"]:+.6f} | '
            f'{delta["candidate_upper_bound"]:+.6f} | '
            f'{delta["dense_overlap_at_100"]:+.6f} | '
            f'{selected["utility_delta"]:+.6f} | '
            f'{touch["added_touch_ratio_mean"]:.4f} | '
            f'{touch["touched_doc_fraction_mean"]:.4f} |'
        )
    lines.extend([
        '',
        '## Gate',
        '',
        f'Passing sparse configurations: '
        f'`{payload["gate"]["passing_count"]}` / '
        f'`{payload["gate"]["candidate_count"]}`.',
        '',
        'The gate requires rank at most 32, TopK at most 16, at least 75% of',
        'the direct-field oracle utility, non-negative macro retrieval deltas,',
        'mean residual posting touches at most 50% of the anchor, and mean',
        'touched-document fraction at most 35%. One-sided query/document',
        'controls must remain below 75% oracle retention; otherwise the',
        'surface does not establish a joint interaction requirement.',
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    rows = list(read_jsonl(args.teacher_pairs))
    requested = set(parse_csv(args.datasets))
    if requested:
        rows = [row for row in rows if str(row['dataset']) in requested]
    if not rows:
        raise ValueError('no teacher pairs selected')
    field, query_keys, docs, field_summary = build_penalty_field(rows)
    if args.limit_queries > 0:
        allowed_queries = set(query_keys[:args.limit_queries])
        rows = [row for row in rows if query_key(row) in allowed_queries]
        field, query_keys, docs, field_summary = build_penalty_field(rows)

    with psycopg.connect(args.dsn) as conn:
        surfaces, query_surfaces = prepare_query_surfaces(
            conn,
            args=args,
            query_keys=query_keys,
        )
    baseline = baseline_summary(
        candidate_k=args.candidate_k,
        query_keys=query_keys,
        query_surfaces=query_surfaces,
    )
    u, singular, vt = factorize(field)
    spectrum = singular_spectrum(singular)
    nonzero_field = np.abs(field) > 1.0e-15
    target_margins = [
        abs(float(row['anchor_margin']))
        for row in rows
        if row['role'] == 'target_gain'
        and abs(float(row['anchor_margin'])) > 1.0e-15
    ]
    field_values = np.abs(field[nonzero_field])
    margin_scale = float(np.median(target_margins)) if target_margins else 1.0
    field_scale = float(np.median(field_values)) if field_values.size else 1.0
    lambda_base = margin_scale / max(field_scale, 1.0e-12)
    multipliers = numeric_csv(args.scale_multipliers, float)
    lambdas = [lambda_base * value for value in multipliers]

    methods = []
    oracle_touch = direct_touch_stats(
        field,
        docs=docs,
        query_keys=query_keys,
        query_surfaces=query_surfaces,
        surfaces=surfaces,
    )
    methods.append(method_row(
        baseline=baseline,
        candidate_k=args.candidate_k,
        docs=docs,
        lambdas=lambdas,
        method='direct_field_oracle',
        penalty=field,
        query_keys=query_keys,
        query_surfaces=query_surfaces,
        surfaces=surfaces,
        touch_stats=oracle_touch,
        touched_field=nonzero_field,
    ))

    query_only = np.repeat(
        np.mean(field, axis=1, keepdims=True),
        field.shape[1],
        axis=1,
    )
    query_touch = np.abs(query_only) > 1.0e-15
    methods.append(method_row(
        baseline=baseline,
        candidate_k=args.candidate_k,
        docs=docs,
        lambdas=lambdas,
        method='query_only_bias',
        penalty=query_only,
        query_keys=query_keys,
        query_surfaces=query_surfaces,
        surfaces=surfaces,
        touch_stats=direct_touch_stats(
            query_only,
            docs=docs,
            query_keys=query_keys,
            query_surfaces=query_surfaces,
            surfaces=surfaces,
        ),
        touched_field=query_touch,
    ))

    doc_bias = np.mean(field, axis=0, keepdims=True)
    doc_only = np.repeat(doc_bias, field.shape[0], axis=0)
    doc_touch = np.abs(doc_only) > 1.0e-15
    methods.append(method_row(
        baseline=baseline,
        candidate_k=args.candidate_k,
        docs=docs,
        lambdas=lambdas,
        method='document_only_bias',
        penalty=doc_only,
        query_keys=query_keys,
        query_surfaces=query_surfaces,
        surfaces=surfaces,
        touch_stats=direct_touch_stats(
            doc_only,
            docs=docs,
            query_keys=query_keys,
            query_surfaces=query_surfaces,
            surfaces=surfaces,
        ),
        touched_field=doc_touch,
    ))

    ranks = numeric_csv(args.ranks, int)
    topks = numeric_csv(args.topks, int)
    factor_artifacts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for rank in ranks:
        query_factor, doc_factor = dense_factors(
            u,
            singular,
            vt,
            rank=rank,
        )
        dense_penalty = query_factor @ doc_factor.T
        dense_touched = (
            (np.abs(query_factor) > 1.0e-15).astype(np.int8)
            @ (np.abs(doc_factor) > 1.0e-15).astype(np.int8).T
        ) > 0
        dense_touch = factor_touch_stats(
            query_factor,
            doc_factor,
            docs=docs,
            query_keys=query_keys,
            query_surfaces=query_surfaces,
            surfaces=surfaces,
        )
        methods.append(method_row(
            baseline=baseline,
            candidate_k=args.candidate_k,
            docs=docs,
            lambdas=lambdas,
            method='dense_low_rank',
            penalty=dense_penalty,
            query_keys=query_keys,
            query_surfaces=query_surfaces,
            rank=rank,
            surfaces=surfaces,
            touch_stats=dense_touch,
            touched_field=dense_touched,
        ))
        for topk in topks:
            if topk > rank:
                continue
            sparse_query = topk_rows(query_factor, topk)
            sparse_doc = topk_rows(doc_factor, topk)
            sparse_query, sparse_doc, refit = refit_global_scale(
                field,
                sparse_query,
                sparse_doc,
            )
            sparse_penalty = sparse_query @ sparse_doc.T
            if topk == rank and not np.allclose(
                sparse_penalty,
                dense_penalty,
                atol=1.0e-10,
                rtol=1.0e-8,
            ):
                raise RuntimeError(
                    f'dense/sparse parity failed at rank={rank}, topk={topk}'
                )
            active_query = np.abs(sparse_query) > 1.0e-15
            active_doc = np.abs(sparse_doc) > 1.0e-15
            sparse_touched = (
                active_query.astype(np.int8)
                @ active_doc.astype(np.int8).T
            ) > 0
            row = method_row(
                baseline=baseline,
                candidate_k=args.candidate_k,
                docs=docs,
                lambdas=lambdas,
                method='sparse_bilinear',
                penalty=sparse_penalty,
                query_keys=query_keys,
                query_surfaces=query_surfaces,
                rank=rank,
                surfaces=surfaces,
                topk=topk,
                touch_stats=factor_touch_stats(
                    sparse_query,
                    sparse_doc,
                    docs=docs,
                    query_keys=query_keys,
                    query_surfaces=query_surfaces,
                    surfaces=surfaces,
                ),
                touched_field=sparse_touched,
            )
            row['refit_scale'] = refit
            methods.append(row)
            factor_artifacts[f'r{rank}_k{topk}'] = (
                sparse_query,
                sparse_doc,
            )

    oracle = methods[0]
    oracle_utility = float(oracle['selected']['utility_delta'])
    gate = select_gate(methods, oracle_utility=oracle_utility)
    output_json = args.output_root / 'm1501_factorability.json'
    output_md = args.output_root / 'm1501_factorability.md'
    output_npz = args.output_root / 'm1501_selected_factors.npz'
    payload = {
        'baseline': baseline,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'field': field_summary,
        'gate': gate,
        'lambda_base': lambda_base,
        'methods': methods,
        'outputs': {
            'factors': str(output_npz),
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1501_sparse_bilinear_factorability_v1',
        'spectrum': spectrum,
        'surface': {
            'anchor': 'M549U/PPLX-1024 native atom table score',
            'candidate_k': args.candidate_k,
            'datasets': sorted(surfaces),
            'doc_counts': {
                dataset: len(surface.doc_ids)
                for dataset, surface in surfaces.items()
            },
        },
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    selected = gate.get('selected')
    if selected is not None:
        key = f'r{selected["rank"]}_k{selected["topk"]}'
        factors = factor_artifacts.get(key)
        if factors is not None:
            np.savez_compressed(
                output_npz,
                document_factors=factors[1].astype(np.float32),
                document_keys=np.asarray(
                    [f'{dataset}\t{doc_id}' for dataset, doc_id in docs],
                ),
                query_factors=factors[0].astype(np.float32),
                query_keys=np.asarray(
                    [f'{dataset}\t{query_id}'
                     for dataset, query_id in query_keys],
                ),
            )
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    return payload


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({
        'decision': payload['gate']['decision'],
        'output': payload['outputs']['json'],
        'selected': payload['gate']['selected'],
    }, sort_keys=True))


if __name__ == '__main__':
    main()
