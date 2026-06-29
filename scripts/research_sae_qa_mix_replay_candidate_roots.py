#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from typing import Any, Iterable, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build QA missing-family plus old-data replay candidate roots.',
    )
    parser.add_argument('--new-root', type=Path, required=True)
    parser.add_argument('--old-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--old-rows-per-new', type=float, required=True)
    parser.add_argument('--max-new-rows', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42625)
    parser.add_argument('--split', default='train')
    parser.add_argument('--new-source-prefix', default='mix_new')
    parser.add_argument('--old-source-prefix', default='mix_replay')
    parser.add_argument(
        '--old-sampling',
        choices=['stratified_source_family', 'random'],
        default='stratified_source_family',
    )
    parser.add_argument('--note', default='')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def load_rows(root: Path) -> list[dict[str, Any]]:
    rows_path = root / 'candidate_rows.jsonl'
    if not rows_path.is_file():
        raise FileNotFoundError(rows_path)
    return list(read_jsonl(rows_path))


def sample_rows(
    rows: Sequence[dict[str, Any]],
    *,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    if count >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    positions = list(range(len(rows)))
    rng.shuffle(positions)
    return [rows[index] for index in positions[:count]]


def sample_old_rows(
    rows: Sequence[dict[str, Any]],
    *,
    count: int,
    seed: int,
    mode: str,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    if count >= len(rows):
        return list(rows)
    if mode == 'random':
        return sample_rows(rows, count=count, seed=seed)
    if mode != 'stratified_source_family':
        raise ValueError(f'unknown old sampling mode: {mode}')

    rng = random.Random(seed)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        family = str(row.get('source_family') or 'unknown')
        by_family[family].append(row)

    total = len(rows)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for family, family_rows in by_family.items():
        raw = count * len(family_rows) / total
        quota = int(raw)
        quotas[family] = min(quota, len(family_rows))
        assigned += quotas[family]
        remainders.append((raw - quota, family))

    for _remainder, family in sorted(remainders, reverse=True):
        if assigned >= count:
            break
        if quotas[family] >= len(by_family[family]):
            continue
        quotas[family] += 1
        assigned += 1

    sampled: list[dict[str, Any]] = []
    for family in sorted(by_family):
        family_rows = list(by_family[family])
        rng.shuffle(family_rows)
        sampled.extend(family_rows[: quotas[family]])
    rng.shuffle(sampled)
    return sampled[:count]


def normalized_row(
    row: dict[str, Any],
    *,
    component: str,
    source_prefix: str,
    source_root: Path,
    split: str,
    index: int,
) -> dict[str, Any]:
    output = dict(row)
    original_family = str(output.get('source_family') or 'unknown')
    output['source_family'] = f'{source_prefix}:{original_family}'
    output['mix_component'] = component
    output['mix_source_root'] = str(source_root)
    output['split'] = split
    original_id = str(output.get('id') or output.get('query_id') or index)
    output['id'] = f'{component}:{index}:{original_id}'
    return output


def collect_used_ids(rows: Sequence[dict[str, Any]]) -> tuple[set[str], set[str]]:
    query_ids = {str(row['query_id']) for row in rows}
    doc_ids = {
        str(doc_id)
        for row in rows
        for doc_id in row.get('candidate_doc_ids', [])
    }
    return query_ids, doc_ids


def write_filtered_jsonl(
    *,
    roots: Sequence[Path],
    source_name: str,
    output_path: Path,
    wanted_ids: set[str],
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with output_path.open('w', encoding='utf-8') as output:
        for root in roots:
            source_path = root / source_name
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            for row in read_jsonl(source_path):
                row_id = str(row['id'])
                if row_id not in wanted_ids or row_id in seen:
                    continue
                output.write(json.dumps(row, sort_keys=True) + '\n')
                seen.add(row_id)
    missing = wanted_ids - seen
    if missing:
        sample = ', '.join(sorted(missing)[:5])
        raise ValueError(
            f'missing {len(missing)} ids in {source_name}; sample={sample}',
        )
    return len(seen)


def write_filtered_qrels(
    *,
    roots: Sequence[Path],
    output_path: Path,
    wanted_queries: set[str],
    wanted_docs: set[str],
) -> int:
    merged: dict[str, dict[str, float]] = {}
    for root in roots:
        qrels_path = root / 'quality_qrels.json'
        if not qrels_path.is_file():
            continue
        payload = json.loads(qrels_path.read_text(encoding='utf-8'))
        for query_id, values in payload.items():
            query_id = str(query_id)
            if query_id not in wanted_queries:
                continue
            target = merged.setdefault(query_id, {})
            for doc_id, score in values.items():
                doc_id = str(doc_id)
                if doc_id not in wanted_docs:
                    continue
                score_value = float(score)
                current = target.get(doc_id)
                if current is None or score_value > current:
                    target[doc_id] = score_value
    write_json(output_path, merged)
    return sum(len(values) for values in merged.values())


def source_family_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    return dict(
        sorted(Counter(str(row.get('source_family') or 'unknown') for row in rows).items()),
    )


def row_category_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    return dict(
        sorted(Counter(str(row.get('row_category') or 'unknown') for row in rows).items()),
    )


def main() -> int:
    args = parse_args()
    if args.old_rows_per_new < 0.0:
        raise ValueError('--old-rows-per-new must be non-negative')

    new_rows_all = load_rows(args.new_root)
    old_rows_all = load_rows(args.old_root)
    new_count = len(new_rows_all)
    if args.max_new_rows > 0:
        new_count = min(new_count, int(args.max_new_rows))
    new_rows = sample_rows(
        new_rows_all,
        count=new_count,
        seed=int(args.seed) + 11,
    )
    old_target = int(round(len(new_rows) * float(args.old_rows_per_new)))
    old_rows = sample_old_rows(
        old_rows_all,
        count=old_target,
        seed=int(args.seed) + 23,
        mode=str(args.old_sampling),
    )

    output_rows: list[dict[str, Any]] = []
    for index, row in enumerate(new_rows):
        output_rows.append(
            normalized_row(
                row,
                component='new',
                source_prefix=str(args.new_source_prefix),
                source_root=args.new_root,
                split=str(args.split),
                index=index,
            ),
        )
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
    roots = [args.new_root, args.old_root]
    written_queries = write_filtered_jsonl(
        roots=roots,
        source_name='queries.jsonl',
        output_path=args.output_root / 'queries.jsonl',
        wanted_ids=query_ids,
    )
    written_docs = write_filtered_jsonl(
        roots=roots,
        source_name='documents.jsonl',
        output_path=args.output_root / 'documents.jsonl',
        wanted_ids=doc_ids,
    )
    written_qrels = write_filtered_qrels(
        roots=roots,
        output_path=args.output_root / 'quality_qrels.json',
        wanted_queries=query_ids,
        wanted_docs=doc_ids,
    )

    summary = {
        'doc_embeddings': written_docs,
        'new_root': str(args.new_root),
        'new_rows': len(new_rows),
        'new_source_family_counts': source_family_counts(new_rows),
        'note': str(args.note),
        'old_root': str(args.old_root),
        'old_rows': len(old_rows),
        'old_rows_per_new': float(args.old_rows_per_new),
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
    write_json(args.output_root / 'mix_replay_summary.json', summary)
    (args.output_root / 'TRAINING_DATA_DO_NOT_DELETE.md').write_text(
        '\n'.join(
            [
                '# QA Mix-Replay Candidate Root: Do Not Delete',
                '',
                'This directory contains generated training/evaluation data for',
                'II-42 QA missing-family mix-replay smoke experiments.',
                '',
                f'- Output root: {args.output_root}',
                f'- New root: {args.new_root}',
                f'- Replay root: {args.old_root}',
                f'- Split: {args.split}',
                f'- Old rows per new row: {args.old_rows_per_new}',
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
