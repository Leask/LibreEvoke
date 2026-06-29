#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from typing import Any, Sequence

from research_sae_qa_mix_replay_candidate_roots import (
    collect_used_ids,
    load_rows,
    normalized_row,
    row_category_counts,
    sample_old_rows,
    source_family_counts,
    write_filtered_jsonl,
    write_filtered_qrels,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build replay-only QA candidate roots from old QA data.',
    )
    parser.add_argument('--old-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--seed', type=int, default=42625)
    parser.add_argument('--split', default='train')
    parser.add_argument('--old-source-prefix', default='replay_only')
    parser.add_argument(
        '--old-sampling',
        choices=['stratified_source_family', 'random'],
        default='stratified_source_family',
    )
    parser.add_argument('--note', default='')
    return parser.parse_args()


def duplicate_query_count(rows: Sequence[dict[str, Any]]) -> int:
    counts = Counter(str(row.get('query_id')) for row in rows)
    return sum(max(0, count - 1) for count in counts.values())


def main() -> int:
    args = parse_args()
    if int(args.rows) <= 0:
        raise ValueError('--rows must be positive')

    old_rows_all = load_rows(args.old_root)
    old_rows = sample_old_rows(
        old_rows_all,
        count=int(args.rows),
        seed=int(args.seed) + 23,
        mode=str(args.old_sampling),
    )

    output_rows: list[dict[str, Any]] = []
    for index, row in enumerate(old_rows):
        output_rows.append(
            normalized_row(
                row,
                component='replay',
                source_prefix=str(args.old_source_prefix),
                source_root=args.old_root,
                split=str(args.split),
                index=index,
            ),
        )

    rng = random.Random(int(args.seed) + 37)
    rng.shuffle(output_rows)
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / 'candidate_rows.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for row in output_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')

    query_ids, doc_ids = collect_used_ids(output_rows)
    written_queries = write_filtered_jsonl(
        roots=[args.old_root],
        source_name='queries.jsonl',
        output_path=args.output_root / 'queries.jsonl',
        wanted_ids=query_ids,
    )
    written_docs = write_filtered_jsonl(
        roots=[args.old_root],
        source_name='documents.jsonl',
        output_path=args.output_root / 'documents.jsonl',
        wanted_ids=doc_ids,
    )
    written_qrels = write_filtered_qrels(
        roots=[args.old_root],
        output_path=args.output_root / 'quality_qrels.json',
        wanted_queries=query_ids,
        wanted_docs=doc_ids,
    )

    summary = {
        'doc_embeddings': written_docs,
        'duplicate_query_rows': duplicate_query_count(output_rows),
        'note': str(args.note),
        'old_root': str(args.old_root),
        'old_rows': len(old_rows),
        'old_sampling': str(args.old_sampling),
        'old_source_family_counts': source_family_counts(old_rows),
        'output_root': str(args.output_root),
        'qrels': written_qrels,
        'query_embeddings': written_queries,
        'row_category_counts': row_category_counts(output_rows),
        'rows': len(output_rows),
        'seed': int(args.seed),
        'split': str(args.split),
        'source_family_counts': source_family_counts(output_rows),
    }
    write_json(args.output_root / 'replay_only_summary.json', summary)
    (args.output_root / 'TRAINING_DATA_DO_NOT_DELETE.md').write_text(
        '\n'.join(
            [
                '# QA Replay-Only Candidate Root: Do Not Delete',
                '',
                'This directory contains sampled replay training/evaluation data',
                'for II-42 QA continuation-control experiments.',
                '',
                f'- Output root: {args.output_root}',
                f'- Replay root: {args.old_root}',
                f'- Split: {args.split}',
                f'- Rows: {len(old_rows)}',
                f'- Seed: {args.seed}',
                '',
                'Do not delete unless the dependent smoke runs, reports, and',
                'training decisions are retired or intentionally regenerated.',
                '',
            ],
        ),
        encoding='utf-8',
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
