#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Materialize an M434 policy-teacher candidate root by replacing '
            'dense_scores on selected mined-hard rows with a source-policy score.'
        ),
    )
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--bm25-weight', type=float, default=0.35)
    parser.add_argument(
        '--no-rewrite-dense-scores',
        action='store_true',
        help='Keep dense_scores unchanged; useful when emitting pair preferences only.',
    )
    parser.add_argument(
        '--emit-row-pairwise-preferences',
        action='store_true',
        help='Emit old_teacher_pairwise_preferences from policy false positives.',
    )
    parser.add_argument('--max-pairwise-negatives', type=int, default=8)
    parser.add_argument(
        '--pairwise-require-negative-above-positive',
        action='store_true',
        help='Only emit negatives whose policy score is above the selected qrel positive.',
    )
    parser.add_argument(
        '--rewrite-row-category-prefix',
        action='append',
        default=['mined_hard:'],
        help='Rewrite rows whose row_category starts with this prefix.',
    )
    parser.add_argument(
        '--copy-files',
        action='store_true',
        help='Copy sidecar files instead of symlinking them.',
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi <= lo:
        return [0.0 for _ in values]
    span = hi - lo
    return [(float(value) - lo) / span for value in values]


def should_rewrite(row: dict[str, Any], prefixes: Sequence[str]) -> bool:
    category = str(row.get('row_category') or '')
    return any(category.startswith(prefix) for prefix in prefixes)


def build_pairwise_preferences(
    *,
    labels: Sequence[float],
    teacher: Sequence[float],
    max_negatives: int,
    require_negative_above_positive: bool,
) -> list[dict[str, int]]:
    positives = [
        index for index, value in enumerate(labels)
        if float(value) > 0.0 and index < len(teacher)
    ]
    negatives = [
        index for index, value in enumerate(labels)
        if float(value) <= 0.0 and index < len(teacher)
    ]
    if not positives or not negatives:
        return []
    positive_index = max(positives, key=lambda index: teacher[index])
    negative_indices = sorted(
        negatives,
        key=lambda index: teacher[index],
        reverse=True,
    )
    if require_negative_above_positive:
        positive_score = float(teacher[positive_index])
        negative_indices = [
            index for index in negative_indices
            if float(teacher[index]) > positive_score
        ]
    negative_indices = negative_indices[: max(0, int(max_negatives))]
    return [
        {
            'positive_index': int(positive_index),
            'negative_index': int(negative_index),
        }
        for negative_index in negative_indices
    ]


def safe_link_or_copy(src: Path, dst: Path, *, copy_files: bool) -> None:
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f'will not replace existing sidecar: {dst}')
    if copy_files:
        dst.write_bytes(src.read_bytes())
    else:
        dst.symlink_to(src)


def main() -> int:
    args = parse_args()
    if args.candidate_k <= 0:
        raise ValueError('--candidate-k must be positive')
    if args.output_root.exists():
        raise FileExistsError(f'output root exists: {args.output_root}')
    rows_path = args.input_root / 'candidate_rows.jsonl'
    if not rows_path.is_file():
        raise FileNotFoundError(f'missing candidate_rows.jsonl: {rows_path}')

    args.output_root.mkdir(parents=True)
    for filename in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
        src = args.input_root / filename
        if not src.exists():
            raise FileNotFoundError(f'missing sidecar: {src}')
        safe_link_or_copy(
            src,
            args.output_root / filename,
            copy_files=bool(args.copy_files),
        )

    counters: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    source_families: Counter[str] = Counter()
    rewritten_weight = 0.0
    total_weight = 0.0
    sample_rewrites: list[dict[str, Any]] = []
    output_rows = args.output_root / 'candidate_rows.jsonl'
    with output_rows.open('w', encoding='utf-8') as handle:
        for row in iter_jsonl(rows_path):
            counters['total_rows'] += 1
            category = str(row.get('row_category') or 'unknown')
            family = str(row.get('source_family') or 'unknown')
            categories[category] += 1
            source_families[family] += 1
            row_weight = max(0.0, float(row.get('row_weight') or 1.0))
            total_weight += row_weight

            new_row = dict(row)
            if should_rewrite(row, args.rewrite_row_category_prefix):
                sae_scores = [float(value) for value in row.get('sae_scores') or []]
                bm25_scores = [float(value) for value in row.get('bm25_scores') or []]
                dense_scores = [float(value) for value in row.get('dense_scores') or []]
                labels = [float(value) for value in row.get('labels') or []]
                if (
                    len(sae_scores) >= args.candidate_k
                    and len(bm25_scores) >= args.candidate_k
                    and len(dense_scores) >= args.candidate_k
                    and len(labels) >= args.candidate_k
                ):
                    sae_norm = minmax(sae_scores[: args.candidate_k])
                    bm25_norm = minmax(bm25_scores[: args.candidate_k])
                    teacher = [
                        float(sae + float(args.bm25_weight) * bm25)
                        for sae, bm25 in zip(sae_norm, bm25_norm)
                    ]
                    if not args.no_rewrite_dense_scores:
                        new_row['base_dense_scores'] = dense_scores[: args.candidate_k]
                        new_row['dense_scores'] = teacher
                        counters['rewritten_rows'] += 1
                        rewritten_weight += row_weight
                    new_row['policy_teacher_scores'] = teacher
                    new_row['policy_teacher_source'] = (
                        'minmax(sae_scores)+'
                        f'{float(args.bm25_weight):.6g}*minmax(bm25_scores)'
                    )
                    new_row['policy_teacher_rewrite'] = (
                        not args.no_rewrite_dense_scores
                    )
                    if args.emit_row_pairwise_preferences:
                        preferences = build_pairwise_preferences(
                            labels=labels[: args.candidate_k],
                            teacher=teacher,
                            max_negatives=args.max_pairwise_negatives,
                            require_negative_above_positive=(
                                args.pairwise_require_negative_above_positive
                            ),
                        )
                        new_row['old_teacher_pairwise_preferences'] = preferences
                        new_row['policy_pairwise_source'] = (
                            'qrel_positive_vs_policy_false_positive'
                        )
                        counters['rows_with_pairwise_preferences'] += (
                            1 if preferences else 0
                        )
                        counters['pairwise_preferences'] += len(preferences)
                    if len(sample_rewrites) < 5:
                        sample_rewrites.append(
                            {
                                'id': str(row.get('id') or ''),
                                'query_id': str(row.get('query_id') or ''),
                                'row_category': category,
                                'row_weight': row_weight,
                                'teacher_top_index': max(
                                    range(len(teacher)),
                                    key=teacher.__getitem__,
                                ),
                                'pairwise_preferences': len(
                                    new_row.get('old_teacher_pairwise_preferences')
                                    or [],
                                ),
                                'label_top_index': next(
                                    (
                                        index
                                        for index, value in enumerate(
                                            row.get('labels') or [],
                                        )
                                        if float(value) > 0.0
                                    ),
                                    None,
                                ),
                            },
                        )
                else:
                    counters['rewrite_skipped_score_length'] += 1
            handle.write(json.dumps(new_row, ensure_ascii=False, sort_keys=True) + '\n')

    summary = {
        'bm25_weight': float(args.bm25_weight),
        'candidate_k': int(args.candidate_k),
        'categories': categories.most_common(),
        'counters': dict(sorted(counters.items())),
        'created_from': str(args.input_root),
        'emit_row_pairwise_preferences': bool(args.emit_row_pairwise_preferences),
        'max_pairwise_negatives': int(args.max_pairwise_negatives),
        'no_rewrite_dense_scores': bool(args.no_rewrite_dense_scores),
        'output_root': str(args.output_root),
        'pairwise_require_negative_above_positive': bool(
            args.pairwise_require_negative_above_positive,
        ),
        'rewrite_row_category_prefix': list(args.rewrite_row_category_prefix),
        'rewritten_weight_share': rewritten_weight / max(total_weight, 1.0e-12),
        'sample_rewrites': sample_rewrites,
        'source_families': source_families.most_common(),
        'total_weight': total_weight,
    }
    (args.output_root / 'm434_policy_teacher_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
