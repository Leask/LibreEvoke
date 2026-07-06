#!/usr/bin/env python3
"""Decompose P1 scorer gaps against aligned dense rankings.

M615 is a diagnostic after M608/M611/M614.  It answers whether remaining
candidate-present positives are dense-equivalent failures, fusion/ranking
failures, or examples that the dense teacher itself would not place in top100.
It is not a training script and does not promote a scorer.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_DENSE_ROOT = Path('runs/m608_p1p3_aligned_dense_rankings_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m615_p1p3_dense_rank_gap_decomposition_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Decompose P1.3 M604 gaps using aligned dense rankings.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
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


def load_dense_ranks(
    dense_root: Path,
    *,
    top_k: int,
) -> dict[tuple[str, str], dict[str, int]]:
    dense_ranks: dict[tuple[str, str], dict[str, int]] = {}
    for path in sorted(dense_root.glob('*/dense_rankings.jsonl')):
        dataset = path.parent.name
        for row in iter_jsonl(path):
            query_id = str(row['query_id'])
            doc_ids = row.get('doc_ids')
            if not isinstance(doc_ids, list):
                raise ValueError(f'{path}: doc_ids must be a list')
            dense_ranks[(dataset, query_id)] = {
                str(doc_id): index + 1
                for index, doc_id in enumerate(doc_ids[:top_k])
            }
    return dense_ranks


def dataset_from_gap_path(path: Path) -> str:
    suffix = '_m604_p1_scorer_gap.jsonl'
    name = path.name
    if name.endswith(suffix):
        return name[:-len(suffix)]
    return path.stem


def gap_paths(gap_root: Path) -> list[Path]:
    return sorted(gap_root.glob('*_m604_p1_scorer_gap.jsonl'))


def increment(stats: dict[str, float], key: str, amount: float = 1.0) -> None:
    stats[key] = stats.get(key, 0.0) + amount


def append_number(
    values: dict[str, list[float]],
    key: str,
    value: float | None,
) -> None:
    if value is not None:
        values.setdefault(key, []).append(float(value))


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def ratio(stats: dict[str, float], numerator: str, denominator: str) -> float | None:
    denom = stats.get(denominator, 0.0)
    if denom <= 0.0:
        return None
    return stats.get(numerator, 0.0) / denom


def summarize_stats(
    stats: dict[str, float],
    values: dict[str, list[float]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {key: int(value) for key, value in stats.items()}
    for key in (
        'candidate_present',
        'dense_hit',
        'p1_hit',
        'bm25_hit',
        'fused_hit',
        'under_ranked',
        'candidate_miss',
        'under_ranked_dense_hit',
        'under_ranked_dense_miss',
        'dense_hit_but_p1_miss',
        'dense_hit_but_fused_miss',
        'p1_hit_lost_by_fusion',
        'p1_miss_rescued_by_fusion',
        'bm25_hit_rescued_by_fusion',
        'p1_hit_dense_miss',
    ):
        summary[f'{key}_rate'] = ratio(stats, key, 'positive_count')
    summary['under_ranked_dense_hit_share'] = ratio(
        stats,
        'under_ranked_dense_hit',
        'under_ranked',
    )
    summary['under_ranked_dense_miss_share'] = ratio(
        stats,
        'under_ranked_dense_miss',
        'under_ranked',
    )
    summary['false_topk_dense_hit_rate'] = ratio(
        stats,
        'false_topk_dense_hit',
        'false_topk_count',
    )
    for key, raw_values in values.items():
        summary[f'mean_{key}'] = mean(raw_values)
    return summary


def update_positive_stats(
    *,
    row: dict[str, Any],
    dense_rank: int | None,
    stats: dict[str, float],
    values: dict[str, list[float]],
    top_k: int,
) -> None:
    increment(stats, 'positive_count')
    candidate_present = row.get('candidate_present') is not False
    p1_hit = hit_at(row, 'p1_rank', top_k=top_k)
    bm25_hit = hit_at(row, 'bm25_rank', top_k=top_k)
    fused_hit = hit_at(row, 'fused_rank', top_k=top_k)
    dense_hit = dense_rank is not None and dense_rank <= top_k

    for key, flag in (
        ('candidate_present', candidate_present),
        ('dense_hit', dense_hit),
        ('p1_hit', p1_hit),
        ('bm25_hit', bm25_hit),
        ('fused_hit', fused_hit),
    ):
        if flag:
            increment(stats, key)

    if not candidate_present:
        increment(stats, 'candidate_miss')
    elif not fused_hit:
        increment(stats, 'under_ranked')
        if dense_hit:
            increment(stats, 'under_ranked_dense_hit')
        else:
            increment(stats, 'under_ranked_dense_miss')

    if dense_hit and not p1_hit:
        increment(stats, 'dense_hit_but_p1_miss')
    if dense_hit and not fused_hit:
        increment(stats, 'dense_hit_but_fused_miss')
    if p1_hit and not fused_hit:
        increment(stats, 'p1_hit_lost_by_fusion')
    if not p1_hit and fused_hit:
        increment(stats, 'p1_miss_rescued_by_fusion')
    if bm25_hit and not p1_hit and fused_hit:
        increment(stats, 'bm25_hit_rescued_by_fusion')
    if p1_hit and not dense_hit:
        increment(stats, 'p1_hit_dense_miss')

    append_number(values, 'positive_dense_rank', dense_rank)
    append_number(values, 'positive_p1_rank', rank_value(row, 'p1_rank'))
    append_number(values, 'positive_fused_rank', rank_value(row, 'fused_rank'))
    append_number(values, 'positive_p1_zscore', numeric(row, 'p1_zscore'))
    append_number(values, 'positive_bm25_zscore', numeric(row, 'bm25_zscore'))
    append_number(values, 'positive_fused_zscore', numeric(row, 'fused_zscore'))


def update_negative_stats(
    *,
    row: dict[str, Any],
    dense_rank: int | None,
    stats: dict[str, float],
    values: dict[str, list[float]],
    top_k: int,
) -> None:
    if not hit_at(row, 'fused_rank', top_k=top_k):
        return
    increment(stats, 'false_topk_count')
    if dense_rank is not None and dense_rank <= top_k:
        increment(stats, 'false_topk_dense_hit')
    append_number(values, 'false_topk_dense_rank', dense_rank)
    append_number(values, 'false_topk_p1_zscore', numeric(row, 'p1_zscore'))
    append_number(values, 'false_topk_bm25_zscore', numeric(row, 'bm25_zscore'))
    append_number(values, 'false_topk_fused_zscore', numeric(row, 'fused_zscore'))


def analyze(
    *,
    gap_root: Path,
    dense_root: Path,
    top_k: int,
) -> dict[str, Any]:
    dense_ranks = load_dense_ranks(dense_root, top_k=top_k)
    dataset_stats: dict[str, dict[str, float]] = defaultdict(dict)
    dataset_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )
    total_stats: dict[str, float] = {}
    total_values: dict[str, list[float]] = defaultdict(list)
    path_count = 0

    for path in gap_paths(gap_root):
        path_count += 1
        dataset = dataset_from_gap_path(path)
        for row in iter_jsonl(path):
            query_id = str(row['query_id'])
            doc_id = str(row['doc_id'])
            dense_rank = dense_ranks.get((dataset, query_id), {}).get(doc_id)
            stats = dataset_stats[dataset]
            values = dataset_values[dataset]
            if is_positive(row):
                update_positive_stats(
                    row=row,
                    dense_rank=dense_rank,
                    stats=stats,
                    values=values,
                    top_k=top_k,
                )
                update_positive_stats(
                    row=row,
                    dense_rank=dense_rank,
                    stats=total_stats,
                    values=total_values,
                    top_k=top_k,
                )
            else:
                update_negative_stats(
                    row=row,
                    dense_rank=dense_rank,
                    stats=stats,
                    values=values,
                    top_k=top_k,
                )
                update_negative_stats(
                    row=row,
                    dense_rank=dense_rank,
                    stats=total_stats,
                    values=total_values,
                    top_k=top_k,
                )

    datasets = {
        dataset: summarize_stats(dataset_stats[dataset], dataset_values[dataset])
        for dataset in sorted(dataset_stats)
    }
    return {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'dense_root': str(dense_root),
        'gap_root': str(gap_root),
        'gap_file_count': path_count,
        'top_k': top_k,
        'datasets': datasets,
        'macro': {
            'micro': summarize_stats(total_stats, total_values),
            'dataset_macro': dataset_macro(datasets),
        },
    }


def dataset_macro(datasets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not datasets:
        return {}
    keys = sorted({key for row in datasets.values() for key in row})
    output: dict[str, Any] = {'dataset_count': len(datasets)}
    for key in keys:
        values = [
            float(row[key])
            for row in datasets.values()
            if isinstance(row.get(key), (int, float)) and row.get(key) is not None
        ]
        if values:
            output[key] = sum(values) / len(values)
    return output


def fmt(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def write_markdown(payload: dict[str, Any], output_path: Path) -> None:
    micro = payload['macro']['micro']
    dataset_macro_row = payload['macro']['dataset_macro']
    lines = [
        '# M615 / P1.3 Dense-Rank Gap Decomposition',
        '',
        'Status: diagnostic completed.',
        '',
        'This audit decomposes the M604 P1.3-a010 scorer gap using the aligned ',
        'dense top100 reference from M608. It is diagnostic only and does not ',
        'promote a reranker or train with qrels.',
        '',
        '## Inputs',
        '',
        f"- Gap root: `{payload['gap_root']}`",
        f"- Dense root: `{payload['dense_root']}`",
        f"- Top-k: `{payload['top_k']}`",
        f"- Gap files: `{payload['gap_file_count']}`",
        '',
        '## Macro',
        '',
        '| Macro | Positives | Dense hit | P1 hit | BM25 hit | Fused hit | '
        'Under-ranked | Under-ranked dense-hit share | Dense-hit but P1 miss | '
        'P1 hit lost by fusion | P1 miss rescued by fusion |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        macro_row('Micro', micro),
        macro_row('Dataset macro', dataset_macro_row),
        '',
        '## Dataset Matrix',
        '',
        '| Dataset | Positives | Dense hit | P1 hit | Fused hit | '
        'Under-ranked | Under-ranked dense-hit share | '
        'Under-ranked dense-miss share | P1 hit lost by fusion | '
        'P1 miss rescued by fusion | False top100 dense-hit |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['datasets'].items():
        lines.append(
            f"| `{dataset}` | {fmt(row.get('positive_count'))} | "
            f"{fmt(row.get('dense_hit_rate'))} | "
            f"{fmt(row.get('p1_hit_rate'))} | "
            f"{fmt(row.get('fused_hit_rate'))} | "
            f"{fmt(row.get('under_ranked_rate'))} | "
            f"{fmt(row.get('under_ranked_dense_hit_share'))} | "
            f"{fmt(row.get('under_ranked_dense_miss_share'))} | "
            f"{fmt(row.get('p1_hit_lost_by_fusion_rate'))} | "
            f"{fmt(row.get('p1_miss_rescued_by_fusion_rate'))} | "
            f"{fmt(row.get('false_topk_dense_hit_rate'))} |"
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
    ])
    lines.extend(interpretation_lines(micro))
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def macro_row(label: str, row: dict[str, Any]) -> str:
    return (
        f"| {label} | {fmt(row.get('positive_count'))} | "
        f"{fmt(row.get('dense_hit_rate'))} | "
        f"{fmt(row.get('p1_hit_rate'))} | "
        f"{fmt(row.get('bm25_hit_rate'))} | "
        f"{fmt(row.get('fused_hit_rate'))} | "
        f"{fmt(row.get('under_ranked_rate'))} | "
        f"{fmt(row.get('under_ranked_dense_hit_share'))} | "
        f"{fmt(row.get('dense_hit_but_p1_miss_rate'))} | "
        f"{fmt(row.get('p1_hit_lost_by_fusion_rate'))} | "
        f"{fmt(row.get('p1_miss_rescued_by_fusion_rate'))} |"
    )


def interpretation_lines(micro: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    under_dense_hit = micro.get('under_ranked_dense_hit_share')
    p1_lost = micro.get('p1_hit_lost_by_fusion_rate')
    rescued = micro.get('p1_miss_rescued_by_fusion_rate')
    dense_hit_rate = micro.get('dense_hit_rate')
    p1_hit_rate = micro.get('p1_hit_rate')
    fused_hit_rate = micro.get('fused_hit_rate')

    if under_dense_hit is not None and under_dense_hit >= 0.50:
        lines.append(
            '- Most under-ranked positives are inside aligned dense top100. '
            'This supports first-stage dense-equivalent score-surface repair.',
        )
    elif under_dense_hit is not None:
        lines.append(
            '- Most under-ranked positives are not in aligned dense top100. '
            'Pure dense-equivalent first-stage training has limited room for '
            'these examples; a later qrels-aware or fusion stage may be needed.',
        )

    if p1_lost is not None and p1_lost > 0.01:
        lines.append(
            '- Some positives are P1 top100 but are lost after fusion.  This '
            'points to fusion normalization/alpha interaction rather than '
            'posting support alone.',
        )
    if rescued is not None and rescued > 0.01:
        lines.append(
            '- Fusion rescues positives that P1 alone misses.  Removing BM25 '
            'or treating dense-equivalence alone as final retrieval would lose '
            'useful signal.',
        )
    if (
        dense_hit_rate is not None
        and p1_hit_rate is not None
        and fused_hit_rate is not None
    ):
        if p1_hit_rate < dense_hit_rate:
            lines.append(
                '- P1 top100 positive recall is below aligned dense top100 '
                'positive recall.  That is a first-stage ordering/calibration '
                'gap on qrels-positive documents.',
            )
        if fused_hit_rate > p1_hit_rate:
            lines.append(
                '- Fused top100 improves over P1 top100 on positives, so the '
                'fixed-alpha fusion layer is currently helpful even if it does '
                'not solve all under-ranked positives.',
            )
    if not lines:
        lines.append('- No dominant failure mode was detected from this surface.')
    return lines


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or (
        output_root / 'm615_p1p3_dense_rank_gap_decomposition.json'
    )
    output_md = args.output_md or (
        output_root / 'm615_p1p3_dense_rank_gap_decomposition.md'
    )
    payload = analyze(
        gap_root=args.gap_root,
        dense_root=args.dense_root,
        top_k=args.top_k,
    )
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(payload, output_md)
    print(f'[m615] wrote {output_json}')
    print(f'[m615] wrote {output_md}')


if __name__ == '__main__':
    main()
