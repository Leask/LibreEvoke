#!/usr/bin/env python3
"""Audit corpus-invariant SPLARE head atoms without qrels or tuning."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluate_m1510_external_splare import (
    build_posting_index,
    iter_jsonl,
    rank_query,
    write_json,
)


SCHEMA = 'm1511_splare_head_atom_audit_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--universal-df-ratio', type=float, default=0.99)
    parser.add_argument('--head-fraction', type=float, default=0.01)
    return parser.parse_args()


@dataclass
class DatasetAtoms:
    dataset: str
    doc_count: int
    query_count: int
    doc_df: Counter[int]
    query_df: Counter[int]

    @property
    def dimensions(self) -> set[int]:
        return set(self.doc_df)

    def universal(self, threshold: float) -> set[int]:
        return {
            dimension
            for dimension, count in self.doc_df.items()
            if count / self.doc_count >= threshold
        }

    def top_dimensions(self, fraction: float) -> set[int]:
        count = max(1, math.ceil(len(self.doc_df) * fraction))
        return {dimension for dimension, _ in self.doc_df.most_common(count)}


def load_dataset_atoms(root: Path, dataset: str) -> DatasetAtoms:
    doc_df: Counter[int] = Counter()
    query_df: Counter[int] = Counter()
    doc_count = 0
    query_count = 0
    for row in iter_jsonl(root / dataset / 'documents.splare.jsonl'):
        doc_df.update(int(value) for value in row['dimensions'])
        doc_count += 1
    for row in iter_jsonl(root / dataset / 'queries.splare.jsonl'):
        query_df.update(int(value) for value in row['dimensions'])
        query_count += 1
    if not doc_count or not query_count:
        raise RuntimeError(f'incomplete M1510 artifacts for {dataset}')
    return DatasetAtoms(
        dataset=dataset,
        doc_count=doc_count,
        query_count=query_count,
        doc_df=doc_df,
        query_df=query_df,
    )


def jaccard(left: set[int], right: set[int]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def lodo_background_atoms(
    target: str,
    datasets: dict[str, DatasetAtoms],
    threshold: float,
) -> set[int]:
    source_sets = [
        atoms.universal(threshold)
        for dataset, atoms in datasets.items()
        if dataset != target
    ]
    if not source_sets:
        return set()
    result = set(source_sets[0])
    for source_set in source_sets[1:]:
        result &= source_set
    return result


def touch_surface(
    root: Path,
    atoms: DatasetAtoms,
    blocked: set[int],
) -> dict[str, float]:
    index = build_posting_index(
        root / atoms.dataset / 'documents.splare.jsonl'
    )
    touched_docs: list[int] = []
    touched_postings: list[int] = []
    active_after_block: list[int] = []
    for query in iter_jsonl(root / atoms.dataset / 'queries.splare.jsonl'):
        kept = [
            (int(dimension), float(weight))
            for dimension, weight in zip(
                query['dimensions'],
                query['weights'],
                strict=True,
            )
            if int(dimension) not in blocked
        ]
        dimensions = [dimension for dimension, _ in kept]
        weights = [weight for _, weight in kept]
        _, costs, _ = rank_query(index, dimensions, weights, 1)
        touched_docs.append(costs['touched_docs'])
        touched_postings.append(costs['touched_postings'])
        active_after_block.append(len(kept))
    return {
        'blocked_dimensions': float(len(blocked)),
        'query_active_after_block_mean': statistics.fmean(active_after_block),
        'zero_active_queries': float(sum(value == 0 for value in active_after_block)),
        'touched_doc_ratio_mean': (
            statistics.fmean(touched_docs) / atoms.doc_count
        ),
        'touched_postings_mean': statistics.fmean(touched_postings),
    }


def audit(
    *,
    root: Path,
    dataset_names: list[str],
    universal_df_ratio: float,
    head_fraction: float,
) -> dict[str, Any]:
    datasets = {
        dataset: load_dataset_atoms(root, dataset)
        for dataset in dataset_names
    }
    pairwise: list[dict[str, Any]] = []
    for left_index, left_name in enumerate(dataset_names):
        for right_name in dataset_names[left_index + 1 :]:
            left = datasets[left_name]
            right = datasets[right_name]
            pairwise.append(
                {
                    'left': left_name,
                    'right': right_name,
                    'universal_intersection': len(
                        left.universal(universal_df_ratio)
                        & right.universal(universal_df_ratio)
                    ),
                    'head_jaccard': jaccard(
                        left.top_dimensions(head_fraction),
                        right.top_dimensions(head_fraction),
                    ),
                }
            )
    rows: list[dict[str, Any]] = []
    residual_full_touch = 0
    for dataset in dataset_names:
        atoms = datasets[dataset]
        blocked = lodo_background_atoms(
            dataset,
            datasets,
            universal_df_ratio,
        )
        before = touch_surface(root, atoms, set())
        after = touch_surface(root, atoms, blocked)
        if after['touched_doc_ratio_mean'] >= 0.95:
            residual_full_touch += 1
        rows.append(
            {
                'dataset': dataset,
                'doc_count': atoms.doc_count,
                'query_count': atoms.query_count,
                'unique_dimensions': len(atoms.dimensions),
                'universal_dimensions': len(
                    atoms.universal(universal_df_ratio)
                ),
                'lodo_blocked_atoms': sorted(blocked),
                'before': before,
                'after_lodo_background_block': after,
            }
        )
    if residual_full_touch >= 2:
        decision = 'pooled_vocabulary_collapse_not_explained_by_few_head_atoms'
    else:
        decision = 'few_corpus_invariant_heads_explain_most_full_touch_cost'
    return {
        'schema': SCHEMA,
        'qrels_used': False,
        'selection_tuning_used': False,
        'universal_df_ratio': universal_df_ratio,
        'head_fraction': head_fraction,
        'pairwise': pairwise,
        'rows': rows,
        'decision': decision,
    }


def render_report(result: dict[str, Any]) -> str:
    lines = [
        '# M1511 SPLARE Head-Atom Audit',
        '',
        'This audit uses no qrels and performs no threshold search. Each target',
        'dataset blocks only atoms that are universal in every other dataset.',
        '',
        f"Decision: **{result['decision']}**",
        '',
        '| Dataset | Universal atoms | LODO blocked | Touch ratio before | '
        'Touch ratio after | Active after |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in result['rows']:
        lines.append(
            '| {dataset} | {universal} | {blocked} | {before:.4f} | '
            '{after:.4f} | {active:.2f} |'.format(
                dataset=row['dataset'],
                universal=row['universal_dimensions'],
                blocked=len(row['lodo_blocked_atoms']),
                before=row['before']['touched_doc_ratio_mean'],
                after=row['after_lodo_background_block'][
                    'touched_doc_ratio_mean'
                ],
                active=row['after_lodo_background_block'][
                    'query_active_after_block_mean'
                ],
            )
        )
    lines.extend(
        [
            '',
            'The blocked set is an observability diagnostic, not a promoted',
            'retrieval policy. Quality is intentionally not optimized here.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    result = audit(
        root=args.input_root,
        dataset_names=args.datasets,
        universal_df_ratio=args.universal_df_ratio,
        head_fraction=args.head_fraction,
    )
    write_json(args.output, result)
    args.output.with_suffix('.md').write_text(
        render_report(result),
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
