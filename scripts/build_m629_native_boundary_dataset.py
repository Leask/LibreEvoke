#!/usr/bin/env python3
"""Build M629 native-boundary training rows from full M604 exports.

M629 keeps the P1.3-a010 first stage frozen and changes only the second-stage
training surface.  Unlike M628, this builder keeps the true native top100
boundary: full top100 rows, full ranks 101-300, sampled ranks 301-1000, and
all candidate-present positives.  Candidate-miss positives are counted for
audit only and are not emitted as trainable rows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_m628_top100_promotion_dataset import atom_features
from build_m628_top100_promotion_dataset import gap_paths
from build_m628_top100_promotion_dataset import idf_from_token_sets
from build_m628_top100_promotion_dataset import lexical_features
from build_m628_top100_promotion_dataset import load_atom_rows
from build_m628_top100_promotion_dataset import margin_features
from build_m628_top100_promotion_dataset import query_local_features
from build_m628_top100_promotion_dataset import rank_value
from build_m628_top100_promotion_dataset import stable_split
from build_m628_top100_promotion_dataset import text_from_atom
from build_m628_top100_promotion_dataset import tokenize
from build_m628_top100_promotion_dataset import iter_jsonl


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m629_p1p3_native_boundary_dataset_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M629 native-boundary scorer dataset.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-jsonl', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--datasets')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--boundary-max-rank', type=int, default=300)
    parser.add_argument('--tail-max-rank', type=int, default=1000)
    parser.add_argument('--tail-negative-stride', type=int, default=5)
    parser.add_argument('--max-tail-negatives-per-query', type=int, default=160)
    parser.add_argument('--split-salt', default='m629-p1p3-v1')
    parser.add_argument('--train-fraction', type=float, default=0.8)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.boundary_max_rank <= args.top_k:
        raise ValueError('--boundary-max-rank must exceed --top-k')
    if args.tail_max_rank < args.boundary_max_rank:
        raise ValueError('--tail-max-rank must be >= --boundary-max-rank')
    if args.tail_negative_stride < 0:
        raise ValueError('--tail-negative-stride must be non-negative')
    if args.max_tail_negatives_per_query < 0:
        raise ValueError('--max-tail-negatives-per-query must be non-negative')
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError('--train-fraction must be between 0 and 1')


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


def fused_rank(row: dict[str, Any]) -> int | None:
    return rank_value(row, 'fused_rank')


def is_positive(row: dict[str, Any]) -> bool:
    return int(row.get('label') or 0) > 0


def row_category(
    row: dict[str, Any],
    *,
    args: argparse.Namespace,
    tail_count: int,
) -> tuple[str, bool]:
    if row.get('candidate_present') is False:
        return 'candidate_miss_positive', False
    rank = fused_rank(row)
    if rank is None:
        return 'unranked_candidate', False
    if is_positive(row):
        return 'candidate_present_positive', True
    if rank <= args.top_k:
        return 'top100_negative', True
    if rank <= args.boundary_max_rank:
        return 'boundary_101_300_negative', True
    if rank <= args.tail_max_rank:
        if args.tail_negative_stride == 0:
            return 'tail_301_1000_negative_unsampled', False
        if tail_count >= args.max_tail_negatives_per_query:
            return 'tail_301_1000_negative_unsampled', False
        if (rank - args.boundary_max_rank) % args.tail_negative_stride == 0:
            return 'tail_301_1000_negative_sampled', True
        return 'tail_301_1000_negative_unsampled', False
    return 'beyond_tail_negative', False


def base_output_row(
    row: dict[str, Any],
    *,
    category: str,
    split: str,
    top_k: int,
) -> dict[str, Any]:
    rank = fused_rank(row)
    return {
        'bm25_rank': row.get('bm25_rank'),
        'bm25_rr': row.get('bm25_rr'),
        'bm25_score': row.get('bm25_score'),
        'bm25_zscore': row.get('bm25_zscore'),
        'boundary_category': category,
        'candidate_present': row.get('candidate_present') is not False,
        'dataset': row['dataset'],
        'doc_id': str(row['doc_id']),
        'fused_rank': rank,
        'fused_score': row.get('fused_score'),
        'fused_zscore': row.get('fused_zscore'),
        'is_baseline_top100': bool(rank is not None and rank <= top_k),
        'label': int(row.get('label') or 0),
        'p1_rank': row.get('p1_rank'),
        'p1_rr': row.get('p1_rr'),
        'p1_score': row.get('p1_score'),
        'p1_zscore': row.get('p1_zscore'),
        'query_id': str(row['query_id']),
        'rel_score': float(row.get('rel_score') or 0.0),
        'source_count': row.get('source_count'),
        'split': split,
        'training_eligible': True,
    }


def boundary_features(row: dict[str, Any]) -> dict[str, float]:
    rank = fused_rank(row)
    p1_rank = rank_value(row, 'p1_rank')
    bm25_rank = rank_value(row, 'bm25_rank')
    rank_or_zero = float(rank or 0)
    p1_rank_or_zero = float(p1_rank or 0)
    bm25_rank_or_zero = float(bm25_rank or 0)
    return {
        'bm25_minus_p1_rank': bm25_rank_or_zero - p1_rank_or_zero,
        'boundary_distance_to_100': rank_or_zero - 100.0 if rank else 0.0,
        'boundary_distance_abs_100': abs(rank_or_zero - 100.0) if rank else 0.0,
        'is_boundary_101_150': 1.0 if rank and 101 <= rank <= 150 else 0.0,
        'is_boundary_151_200': 1.0 if rank and 151 <= rank <= 200 else 0.0,
        'is_boundary_201_300': 1.0 if rank and 201 <= rank <= 300 else 0.0,
        'is_rank_301_1000': 1.0 if rank and 301 <= rank <= 1000 else 0.0,
        'is_top100': 1.0 if rank and rank <= 100 else 0.0,
        'is_top20': 1.0 if rank and rank <= 20 else 0.0,
        'is_top50': 1.0 if rank and rank <= 50 else 0.0,
        'is_top80': 1.0 if rank and rank <= 80 else 0.0,
        'p1_minus_bm25_rank': p1_rank_or_zero - bm25_rank_or_zero,
    }


def group_rows(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['query_id'])].append(row)
    return grouped


def enrich_dataset_rows(
    *,
    args: argparse.Namespace,
    dataset: str,
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidate_rows = [
        row for row in rows
        if row.get('candidate_present') is not False
    ]
    grouped = group_rows(candidate_rows)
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
        query_id = str(row['query_id'])
        doc_id = str(row['doc_id'])
        row.update(margin_features(row))
        row.update(boundary_features(row))
        row.update(local_features.get(query_id, {}).get(doc_id, {}))
        row.update(lexical_features(
            doc_tokens=doc_tokens.get(doc_id, set()),
            idf=idf,
            query_tokens=query_tokens.get(query_id, set()),
        ))
        row['term_coverage'] = row['lexical_coverage']
        row.update(atom_features(
            doc_row=doc_atoms.get(doc_id),
            query_row=query_atoms.get(query_id),
        ))
        row['has_query_text'] = 1.0 if query_id in query_atoms else 0.0
        row['has_doc_text'] = 1.0 if doc_id in doc_atoms else 0.0
        enriched.append(row)
    return enriched


def add_stats(target: dict[str, float], key: str, value: float = 1.0) -> None:
    target[key] = target.get(key, 0.0) + value


def summarize_stats(stats: dict[str, float]) -> dict[str, float]:
    result = dict(sorted(stats.items()))
    positives = stats.get('positive_rows', 0.0)
    if positives:
        result['candidate_miss_positive_share'] = (
            stats.get('candidate_miss_positive', 0.0) / positives
        )
        result['candidate_present_positive_share'] = (
            stats.get('candidate_present_positive', 0.0) / positives
        )
    rows_scanned = stats.get('rows_scanned', 0.0)
    if rows_scanned:
        result['selected_rate'] = stats.get('rows_selected', 0.0) / rows_scanned
    return result


def select_dataset_rows(
    *,
    args: argparse.Namespace,
    dataset: str,
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    stats: dict[str, float] = {}
    selected = []
    tail_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        add_stats(stats, 'rows_scanned')
        if is_positive(row):
            add_stats(stats, 'positive_rows')
        category, keep = row_category(
            row,
            args=args,
            tail_count=tail_counts[str(row.get('query_id'))],
        )
        add_stats(stats, category)
        if not keep:
            continue
        if category == 'tail_301_1000_negative_sampled':
            tail_counts[str(row['query_id'])] += 1
        out = base_output_row(
            row,
            category=category,
            split=stable_split(
                dataset=str(row.get('dataset', dataset)),
                query_id=str(row['query_id']),
                split_salt=args.split_salt,
                train_fraction=args.train_fraction,
            ),
            top_k=args.top_k,
        )
        selected.append(out)
        add_stats(stats, 'rows_selected')
    return selected, stats


def render_markdown(
    path: Path,
    *,
    output_jsonl: Path,
    payload: dict[str, Any],
) -> None:
    macro = payload['macro']
    lines = [
        '# M629 Native-Boundary Dataset',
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
        (
            '| Dataset | Selected | Positives | Candidate miss | '
            '101-300 negatives | Tail sampled |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in sorted(payload['datasets'].items()):
        lines.append(
            f"| `{dataset}` | {row.get('rows_selected', 0)} | "
            f"{row.get('positive_rows', 0)} | "
            f"{row.get('candidate_miss_positive', 0)} | "
            f"{row.get('boundary_101_300_negative', 0)} | "
            f"{row.get('tail_301_1000_negative_sampled', 0)} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_jsonl = (
        args.output_jsonl
        or output_root / 'm629_p1p3_native_boundary_dataset.jsonl'
    )
    output_json = (
        args.output_json
        or output_root / 'm629_p1p3_native_boundary_dataset_summary.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm629_p1p3_native_boundary_dataset_summary.md'
    )
    selected_datasets = parse_datasets(args.datasets)
    split_queries: dict[str, set[str]] = {'eval': set(), 'train': set()}
    global_stats: dict[str, float] = {}
    dataset_stats = {}
    started = time.monotonic()
    with output_jsonl.open('w', encoding='utf-8') as handle:
        for gap_path in gap_paths(args.gap_root):
            dataset = dataset_from_gap_path(gap_path)
            if selected_datasets is not None and dataset not in selected_datasets:
                continue
            rows = list(iter_jsonl(gap_path))
            selected_rows, stats = select_dataset_rows(
                args=args,
                dataset=dataset,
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
            dataset_stats[dataset] = summarize_stats(stats)
            for key, value in stats.items():
                global_stats[key] = global_stats.get(key, 0.0) + value
    payload = {
        'config': {
            'atom_root': str(args.atom_root),
            'boundary_max_rank': args.boundary_max_rank,
            'datasets': sorted(selected_datasets) if selected_datasets else None,
            'gap_root': str(args.gap_root),
            'max_tail_negatives_per_query': args.max_tail_negatives_per_query,
            'split_salt': args.split_salt,
            'tail_max_rank': args.tail_max_rank,
            'tail_negative_stride': args.tail_negative_stride,
            'top_k': args.top_k,
            'train_fraction': args.train_fraction,
        },
        'created_at_unix': time.time(),
        'datasets': dataset_stats,
        'elapsed_seconds': time.monotonic() - started,
        'macro': summarize_stats(global_stats),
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
