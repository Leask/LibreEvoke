#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from typing import Any, Iterable, Sequence


def parse_term_scale(value: str) -> tuple[str, float]:
    if '=' not in value:
        raise argparse.ArgumentTypeError(f'expected TERM=SCALE, got {value!r}')
    term, raw_scale = value.split('=', 1)
    term = term.strip()
    if not term:
        raise argparse.ArgumentTypeError(f'missing term in {value!r}')
    try:
        scale = float(raw_scale)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'invalid scale in {value!r}') from exc
    if scale <= 0.0:
        raise argparse.ArgumentTypeError(f'scale must be positive in {value!r}')
    return term, scale


def parse_duplicate_spec(value: str) -> tuple[str, int, int, int]:
    if '=' not in value:
        raise argparse.ArgumentTypeError(
            f'expected TERM=COPIES[:MIN_POS[:MAX_ROWS]], got {value!r}',
        )
    term, raw = value.split('=', 1)
    term = term.strip()
    if not term:
        raise argparse.ArgumentTypeError(f'missing term in {value!r}')
    parts = raw.split(':')
    try:
        copies = int(parts[0])
        min_positive_rank = int(parts[1]) if len(parts) >= 2 and parts[1] else 0
        max_rows = int(parts[2]) if len(parts) >= 3 and parts[2] else 0
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'invalid duplicate spec {value!r}') from exc
    if copies < 0 or min_positive_rank < 0 or max_rows < 0:
        raise argparse.ArgumentTypeError(f'negative value in {value!r}')
    return term, copies, min_positive_rank, max_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a QA family-guarded replay candidate root.',
    )
    parser.add_argument('--base-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42625)
    parser.add_argument('--split', default='train')
    parser.add_argument('--boost', type=parse_term_scale, action='append', default=[])
    parser.add_argument(
        '--duplicate',
        type=parse_duplicate_spec,
        action='append',
        default=[],
        help='TERM=COPIES[:MIN_POS[:MAX_ROWS]]. Duplicates matching rows.',
    )
    parser.add_argument('--row-weight-cap', type=float, default=8.0)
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


def first_positive_rank(row: dict[str, Any]) -> int | None:
    for index, value in enumerate(row.get('labels') or [], start=1):
        if value:
            return index
    return None


def row_family(row: dict[str, Any]) -> str:
    return str(row.get('source_family') or '')


def matching_terms(row: dict[str, Any], terms: Sequence[str]) -> list[str]:
    family = row_family(row)
    return [term for term in terms if term in family]


def boost_scale(row: dict[str, Any], boosts: Sequence[tuple[str, float]]) -> float:
    scale = 1.0
    family = row_family(row)
    for term, value in boosts:
        if term in family:
            scale = max(scale, float(value))
    return scale


def weighted_row(
    row: dict[str, Any],
    *,
    boosts: Sequence[tuple[str, float]],
    cap: float,
) -> dict[str, Any]:
    output = dict(row)
    try:
        base_weight = float(output.get('row_weight') or 1.0)
    except (TypeError, ValueError):
        base_weight = 1.0
    scale = boost_scale(output, boosts)
    output['row_weight'] = min(float(cap), max(0.0, base_weight * scale))
    if scale != 1.0:
        output['family_guard_weight_scale'] = scale
    return output


def duplicate_rows(
    rows: Sequence[dict[str, Any]],
    *,
    spec: tuple[str, int, int, int],
    seed: int,
) -> list[dict[str, Any]]:
    term, copies, min_positive_rank, max_rows = spec
    if copies <= 0:
        return []
    candidates = []
    for row in rows:
        if term not in row_family(row):
            continue
        rank = first_positive_rank(row)
        if rank is None:
            continue
        if min_positive_rank > 0 and rank < min_positive_rank:
            continue
        candidates.append(row)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    if max_rows > 0:
        candidates = candidates[:max_rows]
    output: list[dict[str, Any]] = []
    for copy_index in range(copies):
        for row_index, row in enumerate(candidates):
            dup = dict(row)
            original_id = str(dup.get('id') or dup.get('query_id') or row_index)
            dup['id'] = f'family_guard_replay:{term}:{copy_index}:{row_index}:{original_id}'
            dup['family_guard_duplicate_of'] = original_id
            dup['family_guard_duplicate_term'] = term
            dup['mix_component'] = 'family_guard_replay'
            output.append(dup)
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
    root: Path,
    source_name: str,
    output_path: Path,
    wanted_ids: set[str],
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with output_path.open('w', encoding='utf-8') as output:
        for row in read_jsonl(root / source_name):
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
    root: Path,
    output_path: Path,
    wanted_queries: set[str],
    wanted_docs: set[str],
) -> int:
    qrels_path = root / 'quality_qrels.json'
    if not qrels_path.is_file():
        write_json(output_path, {})
        return 0
    payload = json.loads(qrels_path.read_text(encoding='utf-8'))
    merged: dict[str, dict[str, float]] = {}
    for query_id, values in payload.items():
        query_id = str(query_id)
        if query_id not in wanted_queries:
            continue
        target = merged.setdefault(query_id, {})
        for doc_id, score in values.items():
            doc_id = str(doc_id)
            if doc_id not in wanted_docs:
                continue
            target[doc_id] = max(float(score), target.get(doc_id, float('-inf')))
    write_json(output_path, merged)
    return sum(len(values) for values in merged.values())


def family_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    return dict(
        sorted(Counter(row_family(row) or 'unknown' for row in rows).items()),
    )


def term_counts(rows: Sequence[dict[str, Any]], terms: Sequence[str]) -> dict[str, int]:
    counts = Counter()
    for row in rows:
        for term in matching_terms(row, terms):
            counts[term] += 1
    return dict(sorted(counts.items()))


def main() -> int:
    args = parse_args()
    base_rows = load_rows(args.base_root)
    boost_terms = [term for term, _scale in args.boost]
    duplicate_terms = [term for term, _copies, _min_rank, _max_rows in args.duplicate]

    duplicated: list[dict[str, Any]] = []
    for index, spec in enumerate(args.duplicate):
        duplicated.extend(
            duplicate_rows(
                base_rows,
                spec=spec,
                seed=int(args.seed) + 1009 + index,
            ),
        )

    output_rows = [
        weighted_row(row, boosts=args.boost, cap=float(args.row_weight_cap))
        for row in [*base_rows, *duplicated]
    ]
    rng = random.Random(int(args.seed) + 37)
    rng.shuffle(output_rows)

    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / 'candidate_rows.jsonl').open('w', encoding='utf-8') as handle:
        for row in output_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')

    query_ids, doc_ids = collect_used_ids(output_rows)
    written_queries = write_filtered_jsonl(
        root=args.base_root,
        source_name='queries.jsonl',
        output_path=args.output_root / 'queries.jsonl',
        wanted_ids=query_ids,
    )
    written_docs = write_filtered_jsonl(
        root=args.base_root,
        source_name='documents.jsonl',
        output_path=args.output_root / 'documents.jsonl',
        wanted_ids=doc_ids,
    )
    written_qrels = write_filtered_qrels(
        root=args.base_root,
        output_path=args.output_root / 'quality_qrels.json',
        wanted_queries=query_ids,
        wanted_docs=doc_ids,
    )

    summary = {
        'base_root': str(args.base_root),
        'base_rows': len(base_rows),
        'boosts': dict(args.boost),
        'doc_embeddings': written_docs,
        'duplicate_specs': [
            {
                'copies': copies,
                'max_rows': max_rows,
                'min_positive_rank': min_rank,
                'term': term,
            }
            for term, copies, min_rank, max_rows in args.duplicate
        ],
        'duplicate_term_counts': term_counts(duplicated, duplicate_terms),
        'duplicated_rows': len(duplicated),
        'family_counts': family_counts(output_rows),
        'note': str(args.note),
        'output_root': str(args.output_root),
        'qrels': written_qrels,
        'query_embeddings': written_queries,
        'row_weight_cap': float(args.row_weight_cap),
        'rows': len(output_rows),
        'seed': int(args.seed),
        'split': str(args.split),
        'weighted_term_counts': term_counts(output_rows, boost_terms),
    }
    write_json(args.output_root / 'family_guard_replay_summary.json', summary)
    (args.output_root / 'TRAINING_DATA_DO_NOT_DELETE.md').write_text(
        '\n'.join(
            [
                '# QA Family Guard Replay Candidate Root: Do Not Delete',
                '',
                'This directory contains derived QA training data for II-42',
                'family-level recall guard experiments.',
                '',
                f'- Output root: {args.output_root}',
                f'- Base root: {args.base_root}',
                f'- Rows: {len(output_rows)}',
                f'- Duplicated replay rows: {len(duplicated)}',
                f'- Seed: {args.seed}',
                '',
                'Do not delete unless dependent runs and reports are retired.',
                '',
            ],
        ),
        encoding='utf-8',
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
