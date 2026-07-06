#!/usr/bin/env python3
"""Build the M616 scorer-recovery dataset from native M604 evidence.

M616 is the transition from the dense-only P1.2/P1.3 diagnostics to a scoped
second-stage scorer experiment.  It does not train a model.  It extracts the
examples a reranker can actually affect:

- candidate-present positives, especially positives below top100;
- current top100 non-positive candidates that block those positives;
- dense-hit/dense-miss tags from the aligned dense reference.

Candidate misses are counted in the summary but excluded from the training
JSONL because a reranker cannot recover documents that are not in the native
candidate pool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_DENSE_ROOT = Path('runs/m608_p1p3_aligned_dense_rankings_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m616_p1p3_scorer_recovery_dataset_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M616 scorer-recovery examples from M604 JSONL.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-jsonl', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--split-salt', default='m616-p1p3-v1')
    parser.add_argument('--train-fraction', type=float, default=0.8)
    parser.add_argument(
        '--tail-negative-stride',
        type=int,
        default=0,
        help='Sample every Nth tail negative after top-k; 0 disables sampling.',
    )
    parser.add_argument(
        '--max-tail-negatives-per-query',
        type=int,
        default=0,
        help='Maximum sampled tail negatives per query; 0 disables sampling.',
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError('--train-fraction must be between 0 and 1')
    if args.tail_negative_stride < 0:
        raise ValueError('--tail-negative-stride must be non-negative')
    if args.max_tail_negatives_per_query < 0:
        raise ValueError('--max-tail-negatives-per-query must be non-negative')
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.dense_root.exists():
        raise FileNotFoundError(args.dense_root)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def rank_value(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        rank = int(value)
    except (TypeError, ValueError):
        return None
    return rank if rank > 0 else None


def numeric(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_positive(row: dict[str, Any]) -> bool:
    label = row.get('label')
    if isinstance(label, bool):
        return False
    if label is not None:
        try:
            return int(label) > 0
        except (TypeError, ValueError):
            return False
    rel_score = numeric(row, 'rel_score')
    return bool(rel_score is not None and rel_score > 0.0)


def hit_at(row: dict[str, Any], key: str, *, top_k: int) -> bool:
    rank = rank_value(row, key)
    return bool(rank is not None and rank <= top_k)


def dataset_from_gap_path(path: Path) -> str:
    suffix = '_m604_p1_scorer_gap.jsonl'
    if path.name.endswith(suffix):
        return path.name[:-len(suffix)]
    return path.stem


def gap_paths(gap_root: Path) -> list[Path]:
    return sorted(gap_root.glob('*_m604_p1_scorer_gap.jsonl'))


def load_dense_ranks(
    dense_root: Path,
    *,
    top_k: int,
) -> dict[tuple[str, str], dict[str, int]]:
    ranks: dict[tuple[str, str], dict[str, int]] = {}
    for path in sorted(dense_root.glob('*/dense_rankings.jsonl')):
        dataset = path.parent.name
        for row in iter_jsonl(path):
            query_id = str(row['query_id'])
            doc_ids = row.get('doc_ids')
            if not isinstance(doc_ids, list):
                raise ValueError(f'{path}: doc_ids must be a list')
            ranks[(dataset, query_id)] = {
                str(doc_id): index + 1
                for index, doc_id in enumerate(doc_ids[:top_k])
            }
    return ranks


def stable_split(
    *,
    dataset: str,
    query_id: str,
    split_salt: str,
    train_fraction: float,
) -> str:
    digest = hashlib.sha256(
        f'{split_salt}\0{dataset}\0{query_id}'.encode('utf-8'),
    ).digest()
    bucket = int.from_bytes(digest[:8], 'big') / float(1 << 64)
    return 'train' if bucket < train_fraction else 'eval'


def increment(stats: dict[str, float], key: str, amount: float = 1.0) -> None:
    stats[key] = stats.get(key, 0.0) + amount


def category_for_row(
    row: dict[str, Any],
    *,
    dense_rank: int | None,
    top_k: int,
) -> str:
    positive = is_positive(row)
    candidate_present = row.get('candidate_present') is not False
    dense_hit = dense_rank is not None and dense_rank <= top_k
    fused_hit = hit_at(row, 'fused_rank', top_k=top_k)

    if positive:
        if not candidate_present:
            return 'candidate_miss_positive'
        if fused_hit:
            return 'top100_positive'
        if dense_hit:
            return 'under_ranked_dense_hit_positive'
        return 'under_ranked_dense_miss_positive'

    if fused_hit:
        if dense_hit:
            return 'top100_negative_dense_hit'
        return 'top100_negative_dense_miss'
    if dense_hit:
        return 'tail_negative_dense_hit'
    return 'tail_negative_dense_miss'


def selected_for_recovery(category: str) -> bool:
    return category in {
        'top100_positive',
        'under_ranked_dense_hit_positive',
        'under_ranked_dense_miss_positive',
        'top100_negative_dense_hit',
        'top100_negative_dense_miss',
    }


def selected_tail_negative(
    row: dict[str, Any],
    *,
    category: str,
    current_count: int,
    max_tail_negatives_per_query: int,
    tail_negative_stride: int,
    top_k: int,
) -> bool:
    if tail_negative_stride <= 0 or max_tail_negatives_per_query <= 0:
        return False
    if current_count >= max_tail_negatives_per_query:
        return False
    if category not in {
        'tail_negative_dense_hit',
        'tail_negative_dense_miss',
    }:
        return False
    rank = rank_value(row, 'fused_rank')
    if rank is None or rank <= top_k:
        return False
    if tail_negative_stride <= 1:
        return True
    return (rank - top_k - 1) % tail_negative_stride == 0


def output_row(
    row: dict[str, Any],
    *,
    category: str,
    dense_rank: int | None,
    split: str,
    top_k: int,
) -> dict[str, Any]:
    positive = is_positive(row)
    recovery_target = category.startswith('under_ranked_')
    return {
        'dataset': str(row['dataset']),
        'query_id': str(row['query_id']),
        'doc_id': str(row['doc_id']),
        'label': 1 if positive else 0,
        'rel_score': numeric(row, 'rel_score') or 0.0,
        'category': category,
        'split': split,
        'recovery_target': recovery_target,
        'dense_miss_recovery_target': (
            category == 'under_ranked_dense_miss_positive'
        ),
        'dense_rank': dense_rank,
        'dense_hit_at_k': dense_rank is not None and dense_rank <= top_k,
        'candidate_present': row.get('candidate_present') is not False,
        'p1_rank': rank_value(row, 'p1_rank'),
        'bm25_rank': rank_value(row, 'bm25_rank'),
        'fused_rank': rank_value(row, 'fused_rank'),
        'p1_score': numeric(row, 'p1_score') or 0.0,
        'bm25_score': numeric(row, 'bm25_score') or 0.0,
        'fused_score': numeric(row, 'fused_score') or 0.0,
        'p1_zscore': numeric(row, 'p1_zscore') or 0.0,
        'bm25_zscore': numeric(row, 'bm25_zscore') or 0.0,
        'fused_zscore': numeric(row, 'fused_zscore') or 0.0,
        'p1_rr': numeric(row, 'p1_rr') or 0.0,
        'bm25_rr': numeric(row, 'bm25_rr') or 0.0,
        'source_count': numeric(row, 'source_count') or 0.0,
    }


def summarize_categories(stats: dict[str, float]) -> dict[str, Any]:
    total = stats.get('rows_scanned', 0.0)
    selected = stats.get('rows_selected', 0.0)
    summary: dict[str, Any] = {
        key: int(value)
        for key, value in sorted(stats.items())
    }
    if total > 0:
        summary['selected_rate'] = selected / total
    positives = stats.get('positive_rows', 0.0)
    if positives > 0:
        for key in (
            'candidate_miss_positive',
            'top100_positive',
            'under_ranked_dense_hit_positive',
            'under_ranked_dense_miss_positive',
        ):
            summary[f'{key}_share_of_positives'] = stats.get(key, 0.0) / positives
    under_ranked = (
        stats.get('under_ranked_dense_hit_positive', 0.0)
        + stats.get('under_ranked_dense_miss_positive', 0.0)
    )
    if under_ranked > 0:
        summary['under_ranked_dense_miss_share'] = (
            stats.get('under_ranked_dense_miss_positive', 0.0) / under_ranked
        )
    return summary


def write_markdown(
    path: Path,
    *,
    summary: dict[str, Any],
    dataset_summaries: dict[str, dict[str, Any]],
    output_jsonl: Path,
) -> None:
    lines = [
        '# M616 / P1.3 Scorer-Recovery Dataset',
        '',
        'Status: dataset built; no scorer trained.',
        '',
        '## Objective',
        '',
        'M616 converts the M604/M615 diagnostics into an auditable second-stage',
        'training surface.  It freezes the P1.3 candidate pool and emits only',
        'examples that a native reranker can affect.',
        '',
        'Candidate misses are counted but excluded from the JSONL because a',
        'reranker cannot recover missing documents.',
        '',
        '## Artifacts',
        '',
        f'- Training JSONL: `{output_jsonl}`',
        f'- Summary JSON: `{path.with_suffix(".json")}`',
        '',
        '## Macro Summary',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key in (
        'rows_scanned',
        'rows_selected',
        'positive_rows',
        'top100_positive',
        'under_ranked_dense_hit_positive',
        'under_ranked_dense_miss_positive',
        'candidate_miss_positive',
        'top100_negative_dense_hit',
        'top100_negative_dense_miss',
        'sampled_tail_negative',
        'selected_rate',
        'under_ranked_dense_miss_share',
    ):
        if key in summary:
            value = summary[key]
            if isinstance(value, float):
                value_text = f'{value:.6f}'
            else:
                value_text = str(value)
            lines.append(f'| {key} | {value_text} |')

    lines.extend([
        '',
        '## Dataset Summary',
        '',
        '| Dataset | Rows selected | Positives | Under dense-hit | '
        'Under dense-miss | Top100 negatives | Tail sampled | Miss positives |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in sorted(dataset_summaries.items()):
        top100_negatives = (
            row.get('top100_negative_dense_hit', 0)
            + row.get('top100_negative_dense_miss', 0)
        )
        lines.append(
            f'| `{dataset}` | {row.get("rows_selected", 0)} | '
            f'{row.get("positive_rows", 0)} | '
            f'{row.get("under_ranked_dense_hit_positive", 0)} | '
            f'{row.get("under_ranked_dense_miss_positive", 0)} | '
            f'{top100_negatives} | '
            f'{row.get("sampled_tail_negative", 0)} | '
            f'{row.get("candidate_miss_positive", 0)} |'
        )

    lines.extend([
        '',
        '## Decision Use',
        '',
        'This dataset is the required input for the next scorer line.  A valid',
        'M617 model must improve Recall@100 and MAP@100 through the native',
        'query path without material NDCG@10/MRR@20 regression.  The old M605',
        'model remains a benchmark only, not a candidate component.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_jsonl = (
        args.output_jsonl
        or output_root / 'm616_p1p3_scorer_recovery_dataset.jsonl'
    )
    output_json = (
        args.output_json
        or output_root / 'm616_p1p3_scorer_recovery_dataset_summary.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm616_p1p3_scorer_recovery_dataset_summary.md'
    )
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    dense_ranks = load_dense_ranks(args.dense_root, top_k=args.top_k)
    global_stats: dict[str, float] = {}
    dataset_stats: dict[str, dict[str, float]] = {}
    split_queries: dict[str, set[str]] = {'train': set(), 'eval': set()}
    tail_negative_counts: dict[tuple[str, str], int] = {}

    start = time.time()
    with output_jsonl.open('w', encoding='utf-8') as handle:
        for gap_path in gap_paths(args.gap_root):
            dataset = dataset_from_gap_path(gap_path)
            stats = dataset_stats.setdefault(dataset, {})
            for row in iter_jsonl(gap_path):
                query_id = str(row['query_id'])
                doc_id = str(row['doc_id'])
                row_dataset = str(row.get('dataset', dataset))
                dense_rank = dense_ranks.get(
                    (row_dataset, query_id),
                    {},
                ).get(doc_id)
                category = category_for_row(
                    row,
                    dense_rank=dense_rank,
                    top_k=args.top_k,
                )
                for target in (global_stats, stats):
                    increment(target, 'rows_scanned')
                    increment(target, category)
                    if is_positive(row):
                        increment(target, 'positive_rows')

                query_key = (row_dataset, query_id)
                select_tail = selected_tail_negative(
                    row,
                    category=category,
                    current_count=tail_negative_counts.get(query_key, 0),
                    max_tail_negatives_per_query=(
                        args.max_tail_negatives_per_query
                    ),
                    tail_negative_stride=args.tail_negative_stride,
                    top_k=args.top_k,
                )
                if not selected_for_recovery(category) and not select_tail:
                    continue
                if select_tail:
                    tail_negative_counts[query_key] = (
                        tail_negative_counts.get(query_key, 0) + 1
                    )
                    for target in (global_stats, stats):
                        increment(target, 'sampled_tail_negative')

                split = stable_split(
                    dataset=row_dataset,
                    query_id=query_id,
                    split_salt=args.split_salt,
                    train_fraction=args.train_fraction,
                )
                split_queries[split].add(f'{row_dataset}\0{query_id}')
                out = output_row(
                    row,
                    category=category,
                    dense_rank=dense_rank,
                    split=split,
                    top_k=args.top_k,
                )
                handle.write(json.dumps(out, sort_keys=True) + '\n')
                for target in (global_stats, stats):
                    increment(target, 'rows_selected')

    dataset_summaries = {
        dataset: summarize_categories(stats)
        for dataset, stats in sorted(dataset_stats.items())
    }
    summary = {
        'created_at_unix': time.time(),
        'elapsed_seconds': time.time() - start,
        'config': {
            'gap_root': str(args.gap_root),
            'dense_root': str(args.dense_root),
            'top_k': args.top_k,
            'split_salt': args.split_salt,
            'train_fraction': args.train_fraction,
            'tail_negative_stride': args.tail_negative_stride,
            'max_tail_negatives_per_query': args.max_tail_negatives_per_query,
        },
        'output_jsonl': str(output_jsonl),
        'macro': summarize_categories(global_stats),
        'split_query_counts': {
            split: len(query_ids)
            for split, query_ids in sorted(split_queries.items())
        },
        'datasets': dataset_summaries,
    }
    output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(
        output_md,
        summary=summary['macro'],
        dataset_summaries=dataset_summaries,
        output_jsonl=output_jsonl,
    )
    return summary


def main() -> None:
    run(parse_args())


if __name__ == '__main__':
    main()
