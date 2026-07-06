#!/usr/bin/env python3
"""Build M628 top100-promotion dataset with stronger global features.

M628 freezes the P1.3-a010 candidate pool and builds a second-stage retrieval
training surface.  It does not change P1.3 postings and does not tune
per-dataset thresholds.  Dataset names are kept for splitting/reporting only;
they are not model features.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m623_auxiliary_teacher_feasibility import idf_from_token_sets
from audit_m623_auxiliary_teacher_feasibility import lexical_score
from audit_m623_auxiliary_teacher_feasibility import tokenize
from build_m616_scorer_recovery_dataset import category_for_row
from build_m616_scorer_recovery_dataset import gap_paths
from build_m616_scorer_recovery_dataset import hit_at
from build_m616_scorer_recovery_dataset import is_positive
from build_m616_scorer_recovery_dataset import iter_jsonl
from build_m616_scorer_recovery_dataset import load_dense_ranks
from build_m616_scorer_recovery_dataset import numeric
from build_m616_scorer_recovery_dataset import output_row
from build_m616_scorer_recovery_dataset import rank_value
from build_m616_scorer_recovery_dataset import selected_for_recovery
from build_m616_scorer_recovery_dataset import selected_tail_negative
from build_m616_scorer_recovery_dataset import stable_split
from build_m616_scorer_recovery_dataset import summarize_categories


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_DENSE_ROOT = Path('runs/m608_p1p3_aligned_dense_rankings_shared15_v1')
DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m628_p1p3_top100_promotion_dataset_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M628 top100-promotion dataset.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-jsonl', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--datasets')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--split-salt', default='m628-p1p3-v1')
    parser.add_argument('--train-fraction', type=float, default=0.8)
    parser.add_argument('--tail-negative-stride', type=int, default=10)
    parser.add_argument('--max-tail-negatives-per-query', type=int, default=64)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.dense_root.exists():
        raise FileNotFoundError(args.dense_root)
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError('--train-fraction must be between 0 and 1')
    if args.tail_negative_stride < 0:
        raise ValueError('--tail-negative-stride must be non-negative')
    if args.max_tail_negatives_per_query < 0:
        raise ValueError('--max-tail-negatives-per-query must be non-negative')


def parse_datasets(value: str | None) -> set[str] | None:
    if value is None:
        return None
    result = {item.strip() for item in value.split(',') if item.strip()}
    return result or None


def dataset_from_gap_path(path: Path) -> str:
    suffix = '_m604_p1_scorer_gap.jsonl'
    if path.name.endswith(suffix):
        return path.name[:-len(suffix)]
    return path.stem


def rank_or_large(row: dict[str, Any], key: str = 'fused_rank') -> int:
    return rank_value(row, key) or 1_000_000_000


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(variance)


def percentile(value: float, values: list[float]) -> float:
    if not values:
        return 0.0
    lower_or_equal = sum(1 for item in values if item <= value)
    return lower_or_equal / len(values)


def rank_percentile(row: dict[str, Any], key: str, *, max_rank: int) -> float:
    rank = rank_value(row, key)
    if rank is None or max_rank <= 1:
        return 0.0
    return max(0.0, 1.0 - ((rank - 1.0) / (max_rank - 1.0)))


def query_local_features(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    values_by_key = {
        key: [numeric(row, key) or 0.0 for row in rows]
        for key in ('p1_score', 'bm25_score', 'fused_score')
    }
    rank_max = {
        key: max((rank_value(row, key) or 0 for row in rows), default=0)
        for key in ('p1_rank', 'bm25_rank', 'fused_rank')
    }
    stats = {
        key: mean_std(values)
        for key, values in values_by_key.items()
    }
    result = {}
    for row in rows:
        doc_id = str(row['doc_id'])
        features = {}
        for key, values in values_by_key.items():
            value = numeric(row, key) or 0.0
            mean, std = stats[key]
            prefix = key.removesuffix('_score')
            features[f'{prefix}_score_qz'] = (
                0.0 if std <= 0.0 else (value - mean) / std
            )
            features[f'{prefix}_score_pct'] = percentile(value, values)
        for key, max_rank in rank_max.items():
            prefix = key.removesuffix('_rank')
            features[f'{prefix}_rank_pct'] = rank_percentile(
                row,
                key,
                max_rank=max_rank,
            )
        result[doc_id] = features
    return result


def load_atom_rows(path: Path, *, ids: set[str]) -> dict[str, dict[str, Any]]:
    rows = {}
    if not path.exists() or not ids:
        return rows
    for row in iter_jsonl(path):
        row_id = row.get('id')
        if not isinstance(row_id, str) or row_id not in ids:
            continue
        rows[row_id] = row
        if len(rows) == len(ids):
            break
    return rows


def text_from_atom(row: dict[str, Any] | None) -> str:
    if not row:
        return ''
    return str(row.get('text') or '')


def atom_map(row: dict[str, Any] | None) -> dict[int, float]:
    if not row:
        return {}
    atom_ids = row.get('atom_ids')
    atom_weights = row.get('atom_weights') or row.get('atom_impacts')
    if not isinstance(atom_ids, list) or not isinstance(atom_weights, list):
        return {}
    result = {}
    for atom_id, weight in zip(atom_ids, atom_weights, strict=False):
        try:
            result[int(atom_id)] = float(weight)
        except (TypeError, ValueError):
            continue
    return result


def atom_features(
    *,
    doc_row: dict[str, Any] | None,
    query_row: dict[str, Any] | None,
) -> dict[str, float]:
    doc_atoms = atom_map(doc_row)
    query_atoms = atom_map(query_row)
    if not doc_atoms or not query_atoms:
        return {
            'atom_conflict_rate': 0.0,
            'atom_negative_mass': 0.0,
            'atom_positive_mass': 0.0,
            'atom_shared_count': 0.0,
            'atom_shared_doc_frac': 0.0,
            'atom_shared_query_frac': 0.0,
            'atom_signed_dot': 0.0,
            'atom_weighted_overlap': 0.0,
        }
    shared = set(doc_atoms) & set(query_atoms)
    positive_mass = 0.0
    negative_mass = 0.0
    signed_dot = 0.0
    weighted_overlap = 0.0
    for atom_id in shared:
        doc_weight = abs(doc_atoms[atom_id])
        query_weight = query_atoms[atom_id]
        contribution = query_weight * doc_weight
        signed_dot += contribution
        weighted_overlap += abs(contribution)
        if query_weight >= 0.0:
            positive_mass += contribution
        else:
            negative_mass += -contribution
    total_mass = positive_mass + negative_mass
    return {
        'atom_conflict_rate': (
            negative_mass / total_mass if total_mass > 0.0 else 0.0
        ),
        'atom_negative_mass': negative_mass,
        'atom_positive_mass': positive_mass,
        'atom_shared_count': float(len(shared)),
        'atom_shared_doc_frac': len(shared) / len(doc_atoms),
        'atom_shared_query_frac': len(shared) / len(query_atoms),
        'atom_signed_dot': signed_dot,
        'atom_weighted_overlap': weighted_overlap,
    }


def lexical_features(
    *,
    doc_tokens: set[str],
    idf: dict[str, float],
    query_tokens: set[str],
) -> dict[str, float]:
    coverage, jaccard = lexical_score(
        doc_tokens=doc_tokens,
        idf=idf,
        query_tokens=query_tokens,
    )
    overlap = doc_tokens & query_tokens
    return {
        'doc_length_tokens': float(len(doc_tokens)),
        'lexical_coverage': coverage,
        'lexical_idf_overlap': sum(idf.get(token, 1.0) for token in overlap),
        'lexical_jaccard': jaccard,
        'lexical_overlap_count': float(len(overlap)),
        'query_length_tokens': float(len(query_tokens)),
    }


def margin_features(row: dict[str, Any]) -> dict[str, float]:
    p1_score = numeric(row, 'p1_score') or 0.0
    bm25_score = numeric(row, 'bm25_score') or 0.0
    fused_score = numeric(row, 'fused_score') or 0.0
    p1_z = numeric(row, 'p1_zscore') or 0.0
    bm25_z = numeric(row, 'bm25_zscore') or 0.0
    fused_z = numeric(row, 'fused_zscore') or 0.0
    fused_rank = rank_value(row, 'fused_rank')
    return {
        'bm25_minus_p1_score': bm25_score - p1_score,
        'fused_minus_bm25_zscore': fused_z - bm25_z,
        'fused_minus_p1_zscore': fused_z - p1_z,
        'p1_minus_bm25_score': p1_score - bm25_score,
        'p1_minus_bm25_zscore': p1_z - bm25_z,
        'rank_window_le_100': 1.0 if hit_at(row, 'fused_rank', top_k=100) else 0.0,
        'rank_window_le_200': (
            1.0 if fused_rank is not None and fused_rank <= 200 else 0.0
        ),
        'rank_window_le_500': (
            1.0 if fused_rank is not None and fused_rank <= 500 else 0.0
        ),
        'rank_window_le_1000': (
            1.0 if fused_rank is not None and fused_rank <= 1000 else 0.0
        ),
    }


def group_rows(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        query_id = row.get('query_id')
        doc_id = row.get('doc_id')
        if query_id is None or doc_id is None:
            continue
        grouped[str(query_id)].append(row)
    return grouped


def selected_rows_for_dataset(
    *,
    args: argparse.Namespace,
    dataset: str,
    dense_ranks: dict[tuple[str, str], dict[str, int]],
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    stats: dict[str, float] = {}
    tail_negative_counts: dict[tuple[str, str], int] = {}
    selected = []
    for row in rows:
        query_id = str(row['query_id'])
        doc_id = str(row['doc_id'])
        row_dataset = str(row.get('dataset', dataset))
        dense_rank = dense_ranks.get((row_dataset, query_id), {}).get(doc_id)
        category = category_for_row(row, dense_rank=dense_rank, top_k=args.top_k)
        stats['rows_scanned'] = stats.get('rows_scanned', 0.0) + 1.0
        stats[category] = stats.get(category, 0.0) + 1.0
        if is_positive(row):
            stats['positive_rows'] = stats.get('positive_rows', 0.0) + 1.0
        query_key = (row_dataset, query_id)
        select_tail = selected_tail_negative(
            row,
            category=category,
            current_count=tail_negative_counts.get(query_key, 0),
            max_tail_negatives_per_query=args.max_tail_negatives_per_query,
            tail_negative_stride=args.tail_negative_stride,
            top_k=args.top_k,
        )
        if not selected_for_recovery(category) and not select_tail:
            continue
        if select_tail:
            tail_negative_counts[query_key] = (
                tail_negative_counts.get(query_key, 0) + 1
            )
            stats['sampled_tail_negative'] = (
                stats.get('sampled_tail_negative', 0.0) + 1.0
            )
        out = output_row(
            row,
            category=category,
            dense_rank=dense_rank,
            split=stable_split(
                dataset=row_dataset,
                query_id=query_id,
                split_salt=args.split_salt,
                train_fraction=args.train_fraction,
            ),
            top_k=args.top_k,
        )
        out['_source_row'] = row
        selected.append(out)
        stats['rows_selected'] = stats.get('rows_selected', 0.0) + 1.0
    return selected, stats


def enrich_dataset_rows(
    *,
    args: argparse.Namespace,
    dataset: str,
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped = group_rows(rows)
    local_features = {
        query_id: query_local_features(query_rows)
        for query_id, query_rows in grouped.items()
    }
    selected_query_ids = {str(row['query_id']) for row in selected_rows}
    selected_doc_ids = {str(row['doc_id']) for row in selected_rows}
    dataset_root = args.atom_root / dataset
    query_atoms = load_atom_rows(
        dataset_root / 'queries.p1_atoms.jsonl',
        ids=selected_query_ids,
    )
    doc_atoms = load_atom_rows(
        dataset_root / 'documents.p1_atoms.jsonl',
        ids=selected_doc_ids,
    )
    query_tokens = {
        query_id: tokenize(text_from_atom(query_atoms.get(query_id)))
        for query_id in selected_query_ids
    }
    doc_tokens = {
        doc_id: tokenize(text_from_atom(doc_atoms.get(doc_id)))
        for doc_id in selected_doc_ids
    }
    idf = idf_from_token_sets(doc_tokens.values())
    enriched = []
    for row in selected_rows:
        source_row = row.pop('_source_row')
        query_id = str(row['query_id'])
        doc_id = str(row['doc_id'])
        row.update(margin_features(source_row))
        row.update(local_features.get(query_id, {}).get(doc_id, {}))
        row.update(lexical_features(
            doc_tokens=doc_tokens.get(doc_id, set()),
            idf=idf,
            query_tokens=query_tokens.get(query_id, set()),
        ))
        row.update(atom_features(
            doc_row=doc_atoms.get(doc_id),
            query_row=query_atoms.get(query_id),
        ))
        row['has_query_text'] = 1.0 if query_id in query_atoms else 0.0
        row['has_doc_text'] = 1.0 if doc_id in doc_atoms else 0.0
        enriched.append(row)
    return enriched


def add_stats(target: dict[str, float], source: dict[str, float]) -> None:
    for key, value in source.items():
        target[key] = target.get(key, 0.0) + value


def render_markdown(
    path: Path,
    *,
    output_jsonl: Path,
    payload: dict[str, Any],
) -> None:
    macro = payload['macro']
    lines = [
        '# M628-A/B / P1.3 Top100 Promotion Dataset',
        '',
        'Status: dataset built; no model trained.',
        '',
        f"- Training JSONL: `{output_jsonl}`",
        f"- Rows selected: `{macro.get('rows_selected', 0)}`",
        f"- Train queries: `{payload['split_query_counts'].get('train', 0)}`",
        f"- Eval queries: `{payload['split_query_counts'].get('eval', 0)}`",
        '',
        '## Macro Summary',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key, value in sorted(macro.items()):
        if isinstance(value, float):
            lines.append(f'| {key} | {value:.6f} |')
        else:
            lines.append(f'| {key} | {value} |')
    lines.extend([
        '',
        '## Dataset Summary',
        '',
        '| Dataset | Selected | Positives | Under dense-miss | Tail negatives |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in sorted(payload['datasets'].items()):
        lines.append(
            f"| `{dataset}` | {row.get('rows_selected', 0)} | "
            f"{row.get('positive_rows', 0)} | "
            f"{row.get('under_ranked_dense_miss_positive', 0)} | "
            f"{row.get('sampled_tail_negative', 0)} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_jsonl = (
        args.output_jsonl
        or output_root / 'm628_p1p3_top100_promotion_dataset.jsonl'
    )
    output_json = (
        args.output_json
        or output_root / 'm628_p1p3_top100_promotion_dataset_summary.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm628_p1p3_top100_promotion_dataset_summary.md'
    )
    selected_datasets = parse_datasets(args.datasets)
    dense_ranks = load_dense_ranks(args.dense_root, top_k=args.top_k)
    global_stats: dict[str, float] = {}
    dataset_stats = {}
    split_queries: dict[str, set[str]] = {'eval': set(), 'train': set()}
    started = time.monotonic()
    with output_jsonl.open('w', encoding='utf-8') as handle:
        for gap_path in gap_paths(args.gap_root):
            dataset = dataset_from_gap_path(gap_path)
            if selected_datasets is not None and dataset not in selected_datasets:
                continue
            rows = list(iter_jsonl(gap_path))
            selected_rows, stats = selected_rows_for_dataset(
                args=args,
                dataset=dataset,
                dense_ranks=dense_ranks,
                rows=rows,
            )
            enriched = enrich_dataset_rows(
                args=args,
                dataset=dataset,
                rows=rows,
                selected_rows=selected_rows,
            )
            for row in enriched:
                split_queries[row['split']].add(
                    f"{row['dataset']}\0{row['query_id']}",
                )
                handle.write(json.dumps(row, sort_keys=True) + '\n')
            dataset_stats[dataset] = summarize_categories(stats)
            add_stats(global_stats, stats)
    payload = {
        'config': {
            'atom_root': str(args.atom_root),
            'datasets': sorted(selected_datasets) if selected_datasets else None,
            'dense_root': str(args.dense_root),
            'gap_root': str(args.gap_root),
            'max_tail_negatives_per_query': args.max_tail_negatives_per_query,
            'split_salt': args.split_salt,
            'tail_negative_stride': args.tail_negative_stride,
            'top_k': args.top_k,
            'train_fraction': args.train_fraction,
        },
        'created_at_unix': time.time(),
        'datasets': dataset_stats,
        'elapsed_seconds': time.monotonic() - started,
        'macro': summarize_categories(global_stats),
        'output_jsonl': str(output_jsonl),
        'split_query_counts': {
            split: len(query_ids)
            for split, query_ids in sorted(split_queries.items())
        },
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, output_jsonl=output_jsonl, payload=payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'output_jsonl': payload['output_jsonl'],
        'rows_selected': payload['macro'].get('rows_selected', 0),
        'split_query_counts': payload['split_query_counts'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
