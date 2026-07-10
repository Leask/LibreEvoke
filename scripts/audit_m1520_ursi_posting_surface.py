#!/usr/bin/env python3
"""Measure an exact URSI semantic-posting surface.

The evaluator is representation agnostic. Keys may be integer concepts,
string concepts, or explicit concept/route pairs. It builds a real inverted
index, enumerates the exact posting union for every query, and optionally
measures quality and BM25-miss recovery. Qrels never affect key selection,
posting construction, or ranking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA = 'm1520_ursi_posting_surface_v1'
QUALITY_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
    'touched_upper_bound',
)
DEFAULT_BACKGROUND_KEYS = frozenset({'__background__', '__null__'})


@dataclass(frozen=True)
class SparseRow:
    row_id: str
    keys: tuple[str, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True)
class ExactIndex:
    doc_ids: tuple[str, ...]
    postings: dict[str, tuple[tuple[int, float], ...]]
    active_counts: tuple[int, ...]
    background_counts: tuple[int, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--qrels', type=Path)
    parser.add_argument('--bm25-rankings', type=Path)
    parser.add_argument('--dense-rankings', type=Path)
    parser.add_argument('--beir15-dataset')
    parser.add_argument('--document-k', type=int, default=96)
    parser.add_argument('--query-k', type=int, default=24)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--vocabulary-size', type=int, default=0)
    parser.add_argument('--bytes-per-posting', type=int, default=8)
    parser.add_argument(
        '--background-keys',
        default=','.join(sorted(DEFAULT_BACKGROUND_KEYS)),
    )
    return parser.parse_args()


def canonical_key(value: Any) -> str:
    if isinstance(value, dict):
        if set(value) != {'concept', 'route'}:
            raise ValueError(
                'key objects must contain exactly concept and route'
            )
        return f'{value["concept"]}#{value["route"]}'
    if isinstance(value, list):
        if len(value) != 2:
            raise ValueError('key arrays must be [concept, route]')
        return f'{value[0]}#{value[1]}'
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise TypeError(f'unsupported posting key: {value!r}')
    return str(value)


def parse_sparse_row(payload: dict[str, Any], path: Path) -> SparseRow:
    row_id = str(payload.get('id') or payload.get('query_id') or '')
    if not row_id:
        raise ValueError(f'{path}: sparse row is missing id')
    raw_keys = payload.get(
        'keys',
        payload.get('dimensions', payload.get('atom_ids')),
    )
    raw_weights = payload.get(
        'weights',
        payload.get('atom_impacts', payload.get('atom_weights')),
    )
    if not isinstance(raw_keys, list) or not isinstance(raw_weights, list):
        raise ValueError(f'{path}: sparse row requires keys and weights')
    if len(raw_keys) != len(raw_weights):
        raise ValueError(f'{path}: keys and weights length mismatch')
    keys = tuple(canonical_key(value) for value in raw_keys)
    if len(set(keys)) != len(keys):
        raise ValueError(f'{path}: duplicate posting keys in {row_id}')
    weights = tuple(float(value) for value in raw_weights)
    if any(not math.isfinite(value) or value < 0.0 for value in weights):
        raise ValueError(f'{path}: weights must be finite and non-negative')
    return SparseRow(row_id=row_id, keys=keys, weights=weights)


def load_sparse_rows(path: Path) -> list[SparseRow]:
    rows: list[SparseRow] = []
    seen: set[str] = set()
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = parse_sparse_row(json.loads(line), path)
            if row.row_id in seen:
                raise ValueError(
                    f'{path}:{line_number}: duplicate id {row.row_id}'
                )
            seen.add(row.row_id)
            rows.append(row)
    if not rows:
        raise ValueError(f'{path}: no sparse rows')
    return rows


def selected_items(
    row: SparseRow,
    top_k: int,
    background_keys: set[str] | frozenset[str],
) -> list[tuple[str, float]]:
    if top_k <= 0:
        raise ValueError('top_k must be positive')
    items = [
        (key, weight)
        for key, weight in zip(row.keys, row.weights, strict=True)
        if weight > 0.0 and key not in background_keys
    ]
    items.sort(key=lambda item: (-item[1], item[0]))
    return items[:top_k]


def build_index(
    rows: Sequence[SparseRow],
    document_k: int,
    background_keys: set[str] | frozenset[str],
) -> ExactIndex:
    postings: dict[str, list[tuple[int, float]]] = {}
    active_counts: list[int] = []
    background_counts: list[int] = []
    for ordinal, row in enumerate(rows):
        items = selected_items(row, document_k, background_keys)
        active_counts.append(len(items))
        background_counts.append(
            sum(
                weight > 0.0 and key in background_keys
                for key, weight in zip(row.keys, row.weights, strict=True)
            )
        )
        for key, weight in items:
            postings.setdefault(key, []).append((ordinal, weight))
    return ExactIndex(
        doc_ids=tuple(row.row_id for row in rows),
        postings={key: tuple(value) for key, value in postings.items()},
        active_counts=tuple(active_counts),
        background_counts=tuple(background_counts),
    )


def percentile(values: Sequence[int | float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def rank_query(
    index: ExactIndex,
    query: SparseRow,
    query_k: int,
    candidate_k: int,
    background_keys: set[str] | frozenset[str],
) -> dict[str, Any]:
    scores: dict[int, float] = {}
    touched: set[int] = set()
    touched_postings = 0
    active_keys = 0
    for key, query_weight in selected_items(
        query,
        query_k,
        background_keys,
    ):
        posting = index.postings.get(key)
        if posting is None:
            continue
        active_keys += 1
        touched_postings += len(posting)
        for ordinal, document_weight in posting:
            touched.add(ordinal)
            scores[ordinal] = (
                scores.get(ordinal, 0.0)
                + query_weight * document_weight
            )
    ranking = sorted(
        scores,
        key=lambda ordinal: (-scores[ordinal], index.doc_ids[ordinal]),
    )[:candidate_k]
    return {
        'active_keys': active_keys,
        'ranking': [index.doc_ids[ordinal] for ordinal in ranking],
        'scores': [scores[ordinal] for ordinal in ranking],
        'touched_docs': {index.doc_ids[ordinal] for ordinal in touched},
        'touched_postings': touched_postings,
    }


def canonical_beir15_id(value: Any, dataset: str | None, kind: str) -> str:
    row_id = str(value)
    if dataset is None:
        return row_id
    prefix = f'beir15:{dataset}:{kind}:'
    return row_id.removeprefix(prefix)


def load_qrels(
    path: Path | None,
    dataset: str | None = None,
) -> dict[str, dict[str, float]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding='utf-8'))
    raw = payload.get('qrels', payload) if isinstance(payload, dict) else None
    if not isinstance(raw, dict):
        raise ValueError(f'{path}: qrels must be an object')
    return {
        canonical_beir15_id(query_id, dataset, 'q'): {
            canonical_beir15_id(doc_id, dataset, 'd'): float(relevance)
            for doc_id, relevance in values.items()
        }
        for query_id, values in raw.items()
    }


def load_rankings(
    path: Path | None,
    dataset: str | None = None,
) -> dict[str, list[str]]:
    if path is None:
        return {}
    rankings: dict[str, list[str]] = {}
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            query_id = canonical_beir15_id(
                payload.get('query_id') or '',
                dataset,
                'q',
            )
            doc_ids = payload.get('doc_ids')
            if not query_id or not isinstance(doc_ids, list):
                raise ValueError(
                    f'{path}:{line_number}: ranking requires query_id/doc_ids'
                )
            if query_id in rankings:
                raise ValueError(f'{path}: duplicate query {query_id}')
            rankings[query_id] = [
                canonical_beir15_id(value, dataset, 'd')
                for value in doc_ids
            ]
    return rankings


def positive_docs(qrel: dict[str, float]) -> set[str]:
    return {doc_id for doc_id, relevance in qrel.items() if relevance > 0.0}


def dcg(relevances: Sequence[float]) -> float:
    return sum(
        (2.0**relevance - 1.0) / math.log2(rank + 2.0)
        for rank, relevance in enumerate(relevances)
    )


def quality_metrics(
    ranking: Sequence[str],
    touched_docs: set[str],
    qrel: dict[str, float],
) -> dict[str, float]:
    positives = positive_docs(qrel)
    if not positives:
        return {name: 0.0 for name in QUALITY_METRICS}
    top_10 = [qrel.get(doc_id, 0.0) for doc_id in ranking[:10]]
    ideal = sorted(qrel.values(), reverse=True)[:10]
    ideal_dcg = dcg(ideal)
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranking[:100], start=1):
        if doc_id in positives:
            hits += 1
            precision_sum += hits / rank
    first_rank = next(
        (
            rank
            for rank, doc_id in enumerate(ranking[:20], start=1)
            if doc_id in positives
        ),
        None,
    )
    candidate_set = set(ranking)
    return {
        'ndcg_at_10': dcg(top_10) / ideal_dcg if ideal_dcg else 0.0,
        'map_at_100': precision_sum / len(positives),
        'recall_at_100': len(set(ranking[:100]) & positives)
        / len(positives),
        'mrr_at_20': 1.0 / first_rank if first_rank else 0.0,
        'candidate_upper_bound': len(candidate_set & positives)
        / len(positives),
        'touched_upper_bound': len(touched_docs & positives)
        / len(positives),
    }


def file_signature(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
        'sha256': digest.hexdigest(),
    }


def summarize_index(
    index: ExactIndex,
    vocabulary_size: int,
    bytes_per_posting: int,
) -> dict[str, Any]:
    dfs = sorted((len(value) for value in index.postings.values()), reverse=True)
    total_postings = sum(dfs)
    head_basis = vocabulary_size or len(dfs)
    head_count = max(1, math.ceil(head_basis * 0.01)) if dfs else 0
    return {
        'documents': len(index.doc_ids),
        'active_keys': len(dfs),
        'vocabulary_size': vocabulary_size or None,
        'total_postings': total_postings,
        'estimated_posting_bytes': total_postings * bytes_per_posting,
        'postings_per_document_mean': statistics.fmean(index.active_counts),
        'postings_per_document_p95': percentile(index.active_counts, 0.95),
        'background_per_document_mean': statistics.fmean(
            index.background_counts
        ),
        'max_df_ratio': dfs[0] / len(index.doc_ids) if dfs else 0.0,
        'head_1pct_basis': head_basis,
        'head_1pct_posting_share': sum(dfs[:head_count])
        / max(total_postings, 1),
    }


def residual_metrics(
    positives: set[str],
    semantic: set[str],
    bm25: Sequence[str],
    dense: Sequence[str],
    candidate_k: int,
) -> dict[str, int | float]:
    bm25_set = set(bm25[:candidate_k])
    dense_set = set(dense[:candidate_k])
    recoverable = positives & dense_set - bm25_set
    recovered = recoverable & semantic
    union = bm25_set | semantic
    return {
        'dense_recoverable_bm25_miss': len(recoverable),
        'semantic_recovered_bm25_miss': len(recovered),
        'residual_recovery': len(recovered) / len(recoverable)
        if recoverable
        else 0.0,
        'bm25_relevant_candidates': len(positives & bm25_set),
        'dense_relevant_candidates': len(positives & dense_set),
        'unified_relevant_candidates': len(positives & union),
        'relevant_total': len(positives),
    }


def mean_fields(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    return {
        key: statistics.fmean(row[key] for row in rows)
        for key in rows[0]
    }


def evaluate_surface(
    documents: Sequence[SparseRow],
    queries: Sequence[SparseRow],
    *,
    qrels: dict[str, dict[str, float]] | None = None,
    bm25_rankings: dict[str, list[str]] | None = None,
    dense_rankings: dict[str, list[str]] | None = None,
    document_k: int = 96,
    query_k: int = 24,
    candidate_k: int = 1000,
    vocabulary_size: int = 0,
    bytes_per_posting: int = 8,
    background_keys: set[str] | frozenset[str] = DEFAULT_BACKGROUND_KEYS,
) -> dict[str, Any]:
    qrels = qrels or {}
    bm25_rankings = bm25_rankings or {}
    dense_rankings = dense_rankings or {}
    index = build_index(documents, document_k, background_keys)
    query_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, float]] = []
    residual_rows: list[dict[str, int | float]] = []
    touch_ratios: list[float] = []
    touched_docs_values: list[int] = []
    touched_postings_values: list[int] = []
    active_key_values: list[int] = []
    for query in queries:
        result = rank_query(
            index,
            query,
            query_k,
            candidate_k,
            background_keys,
        )
        touched_docs = result['touched_docs']
        touched_count = len(touched_docs)
        touched_docs_values.append(touched_count)
        touched_postings_values.append(result['touched_postings'])
        active_key_values.append(result['active_keys'])
        touch_ratios.append(touched_count / len(index.doc_ids))
        row: dict[str, Any] = {
            'query_id': query.row_id,
            'active_keys': result['active_keys'],
            'candidate_count': len(result['ranking']),
            'touched_docs': touched_count,
            'touched_postings': result['touched_postings'],
            'touch_ratio': touch_ratios[-1],
        }
        qrel = qrels.get(query.row_id)
        if qrel:
            row['quality'] = quality_metrics(
                result['ranking'],
                touched_docs,
                qrel,
            )
            quality_rows.append(row['quality'])
            if (
                query.row_id in bm25_rankings
                and query.row_id in dense_rankings
            ):
                row['residual'] = residual_metrics(
                    positive_docs(qrel),
                    set(result['ranking']),
                    bm25_rankings[query.row_id],
                    dense_rankings[query.row_id],
                    candidate_k,
                )
                residual_rows.append(row['residual'])
        query_rows.append(row)
    summary: dict[str, Any] = {
        'queries': len(queries),
        'query_active_mean': statistics.fmean(active_key_values),
        'query_active_p95': percentile(active_key_values, 0.95),
        'touched_docs_mean': statistics.fmean(touched_docs_values),
        'touch_ratio_mean': statistics.fmean(touch_ratios),
        'touch_ratio_p95': percentile(touch_ratios, 0.95),
        'touched_postings_mean': statistics.fmean(touched_postings_values),
        'touched_postings_p95': percentile(
            touched_postings_values,
            0.95,
        ),
    }
    if quality_rows:
        summary['quality'] = mean_fields(quality_rows)
    if residual_rows:
        recoverable = sum(
            int(row['dense_recoverable_bm25_miss'])
            for row in residual_rows
        )
        recovered = sum(
            int(row['semantic_recovered_bm25_miss'])
            for row in residual_rows
        )
        relevant_total = sum(
            int(row['relevant_total']) for row in residual_rows
        )
        summary['residual'] = {
            'queries': len(residual_rows),
            'dense_recoverable_bm25_miss': recoverable,
            'semantic_recovered_bm25_miss': recovered,
            'residual_recovery_micro': recovered / recoverable
            if recoverable
            else 0.0,
            'residual_recovery_macro': statistics.fmean(
                float(row['residual_recovery'])
                for row in residual_rows
                if int(row['dense_recoverable_bm25_miss']) > 0
            )
            if any(
                int(row['dense_recoverable_bm25_miss']) > 0
                for row in residual_rows
            )
            else 0.0,
            'bm25_candidate_upper_bound_micro': sum(
                int(row['bm25_relevant_candidates'])
                for row in residual_rows
            )
            / max(relevant_total, 1),
            'dense_candidate_upper_bound_micro': sum(
                int(row['dense_relevant_candidates'])
                for row in residual_rows
            )
            / max(relevant_total, 1),
            'unified_candidate_upper_bound_micro': sum(
                int(row['unified_relevant_candidates'])
                for row in residual_rows
            )
            / max(relevant_total, 1),
        }
    return {
        'schema': SCHEMA,
        'config': {
            'document_k': document_k,
            'query_k': query_k,
            'candidate_k': candidate_k,
            'vocabulary_size': vocabulary_size or None,
            'bytes_per_posting': bytes_per_posting,
            'background_keys': sorted(background_keys),
            'semantic_impacts': 'non_negative_v1',
        },
        'qrels_usage': 'evaluation_only',
        'index': summarize_index(
            index,
            vocabulary_size,
            bytes_per_posting,
        ),
        'summary': summary,
        'query_rows': query_rows,
    }


def render_report(payload: dict[str, Any]) -> str:
    index = payload['index']
    summary = payload['summary']
    lines = [
        '# M1520 URSI Exact Posting Surface',
        '',
        f'- Documents: {index["documents"]}',
        f'- Queries: {summary["queries"]}',
        f'- Active keys: {index["active_keys"]}',
        f'- Postings/document mean: '
        f'{index["postings_per_document_mean"]:.4f}',
        f'- Max DF ratio: {index["max_df_ratio"]:.6f}',
        f'- Head 1% posting share: '
        f'{index["head_1pct_posting_share"]:.6f}',
        f'- Exact touch mean: {summary["touch_ratio_mean"]:.6f}',
        f'- Exact touch p95: {summary["touch_ratio_p95"]:.6f}',
        '',
    ]
    if 'quality' in summary:
        lines.extend(
            [
                '## Semantic Surface Quality',
                '',
                '| NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | '
                'Touched UB |',
                '| ---: | ---: | ---: | ---: | ---: | ---: |',
                '| '
                + ' | '.join(
                    f'{summary["quality"][name]:.6f}'
                    for name in QUALITY_METRICS
                )
                + ' |',
                '',
            ]
        )
    if 'residual' in summary:
        residual = summary['residual']
        lines.extend(
            [
                '## BM25-Miss Residual Capacity',
                '',
                f'- Dense-recoverable misses: '
                f'{residual["dense_recoverable_bm25_miss"]}',
                f'- Recovered by semantic candidates: '
                f'{residual["semantic_recovered_bm25_miss"]}',
                f'- Micro recovery: '
                f'{residual["residual_recovery_micro"]:.6f}',
                f'- Unified candidate UB: '
                f'{residual["unified_candidate_upper_bound_micro"]:.6f}',
                '',
            ]
        )
    lines.extend(
        [
            '## Truth Boundary',
            '',
            'Qrels are used only after postings, touched sets, and rankings '
            'have been constructed.',
            '',
        ]
    )
    return '\n'.join(lines)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def parse_background_keys(value: str) -> frozenset[str]:
    return frozenset(item.strip() for item in value.split(',') if item.strip())


def main() -> None:
    args = parse_args()
    payload = evaluate_surface(
        load_sparse_rows(args.documents),
        load_sparse_rows(args.queries),
        qrels=load_qrels(args.qrels, args.beir15_dataset),
        bm25_rankings=load_rankings(
            args.bm25_rankings,
            args.beir15_dataset,
        ),
        dense_rankings=load_rankings(
            args.dense_rankings,
            args.beir15_dataset,
        ),
        document_k=args.document_k,
        query_k=args.query_k,
        candidate_k=args.candidate_k,
        vocabulary_size=args.vocabulary_size,
        bytes_per_posting=args.bytes_per_posting,
        background_keys=parse_background_keys(args.background_keys),
    )
    payload['artifacts'] = {
        'documents': file_signature(args.documents),
        'queries': file_signature(args.queries),
        'qrels': file_signature(args.qrels),
        'bm25_rankings': file_signature(args.bm25_rankings),
        'dense_rankings': file_signature(args.dense_rankings),
    }
    write_json(args.output, payload)
    args.output.with_suffix('.md').write_text(
        render_report(payload),
        encoding='utf-8',
    )
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
