#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence


DEFAULT_KS = (20, 50, 100, 200, 400, 800)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit candidate-row score fields as direct rankers.',
    )
    parser.add_argument(
        '--candidate-root',
        action='append',
        required=True,
        help='Spec surface:budget:/path/to/candidate_root',
    )
    parser.add_argument(
        '--score-field',
        action='append',
        default=['bm25_scores'],
        help='Score list field to audit. Use bm25_scores for Qa M7 budgeted RRF.',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ks', default=','.join(str(k) for k in DEFAULT_KS))
    return parser.parse_args()


def parse_colon_spec(raw: str, expected: int) -> list[str]:
    parts = raw.split(':', expected - 1)
    if len(parts) != expected or any(part == '' for part in parts):
        raise ValueError(f'invalid spec: {raw!r}')
    return parts


def parse_ks(raw: str) -> list[int]:
    values = [int(part) for part in raw.split(',') if part.strip()]
    if not values:
        raise ValueError('no --ks values provided')
    if any(value <= 0 for value in values):
        raise ValueError(f'ks must be positive: {values}')
    return sorted(set(values))


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def first_positive_rank(labels: Sequence[float]) -> int | None:
    for index, value in enumerate(labels, start=1):
        if float(value) > 0.0:
            return index
    return None


def score_rank(labels: Sequence[float], scores: Sequence[float]) -> int | None:
    if len(scores) < len(labels):
        raise ValueError(
            f'score length {len(scores)} shorter than labels length {len(labels)}',
        )
    order = sorted(
        range(len(labels)),
        key=lambda index: (-float(scores[index]), index),
    )
    for rank, index in enumerate(order, start=1):
        if float(labels[index]) > 0.0:
            return rank
    return None


def metrics_from_ranks(ranks: Sequence[int | None], ks: Sequence[int]) -> dict[str, Any]:
    finite = [float(rank) for rank in ranks if rank is not None]
    output: dict[str, Any] = {
        'first_positive_rank_mean': float(mean(finite)) if finite else 0.0,
        'hit_count': len(finite),
        'miss_count': len(ranks) - len(finite),
        'queries': len(ranks),
    }
    for k in ks:
        count = sum(1 for rank in ranks if rank is not None and rank <= k)
        output[f'hit@{k}'] = count / max(1, len(ranks))
        output[f'hit_count@{k}'] = count
    return output


def audit_root(
    *,
    root: Path,
    score_fields: Sequence[str],
    ks: Sequence[int],
) -> dict[str, Any]:
    if not (root / 'candidate_rows.jsonl').is_file():
        raise FileNotFoundError(root / 'candidate_rows.jsonl')
    order_ranks: list[int | None] = []
    score_ranks: dict[str, list[int | None]] = {
        field: [] for field in score_fields
    }
    rows = 0
    candidate_lengths: list[int] = []
    for row in iter_jsonl(root / 'candidate_rows.jsonl'):
        labels = [float(value) for value in row.get('labels') or []]
        if not labels:
            raise ValueError(f'row {row.get("id")} has no labels')
        rows += 1
        candidate_lengths.append(len(labels))
        order_ranks.append(first_positive_rank(labels))
        for field in score_fields:
            scores = [float(value) for value in row.get(field) or []]
            score_ranks[field].append(score_rank(labels, scores))
    output: dict[str, Any] = {
        'candidate_length_max': max(candidate_lengths) if candidate_lengths else 0,
        'candidate_length_mean': (
            float(mean(float(value) for value in candidate_lengths))
            if candidate_lengths
            else 0.0
        ),
        'candidate_length_min': min(candidate_lengths) if candidate_lengths else 0,
        'candidate_root': str(root),
        'rankers': {
            'candidate_order': metrics_from_ranks(order_ranks, ks),
        },
        'rows': rows,
    }
    for field, ranks in score_ranks.items():
        output['rankers'][field] = metrics_from_ranks(ranks, ks)
    return output


def write_tsv(path: Path, rows: list[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(str(row.get(column, '')) for column in columns) + '\n')


def main() -> int:
    args = parse_args()
    ks = parse_ks(str(args.ks))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    score_fields = list(dict.fromkeys(str(field) for field in args.score_field))

    roots: dict[str, Any] = {}
    tsv_rows: list[dict[str, Any]] = []
    for raw in args.candidate_root:
        surface, budget, path_text = parse_colon_spec(raw, 3)
        key = f'{surface}:{budget}'
        payload = audit_root(
            root=Path(path_text),
            score_fields=score_fields,
            ks=ks,
        )
        payload['surface'] = surface
        payload['budget'] = budget
        roots[key] = payload
        for ranker, metrics in payload['rankers'].items():
            row = {
                'surface': surface,
                'budget': budget,
                'ranker': ranker,
                'queries': metrics['queries'],
                'miss_count': metrics['miss_count'],
                'first_positive_rank_mean': metrics['first_positive_rank_mean'],
            }
            for k in ks:
                row[f'hit@{k}'] = metrics[f'hit@{k}']
            tsv_rows.append(row)

    summary = {
        'schema_version': 1,
        'ks': ks,
        'roots': roots,
        'score_fields': score_fields,
    }
    summary_path = args.output_dir / 'candidate_score_audit_summary.json'
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    tsv_columns = [
        'surface',
        'budget',
        'ranker',
        'queries',
        'miss_count',
        'first_positive_rank_mean',
    ] + [f'hit@{k}' for k in ks]
    write_tsv(args.output_dir / 'candidate_score_audit_summary.tsv', tsv_rows, tsv_columns)

    lines = ['# QA Candidate Score Audit', '']
    for surface in sorted({row['surface'] for row in tsv_rows}):
        lines.extend([f'## {surface}', ''])
        headers = ['budget', 'ranker'] + [f'hit@{k}' for k in ks]
        lines.append('| ' + ' | '.join(headers) + ' |')
        lines.append('| --- | --- | ' + ' | '.join('---:' for _ in ks) + ' |')
        for row in sorted(
            (item for item in tsv_rows if item['surface'] == surface),
            key=lambda item: (item['budget'], item['ranker']),
        ):
            values = [row['budget'], row['ranker']]
            values.extend(f'{float(row[f"hit@{k}"]):.6f}' for k in ks)
            lines.append('| ' + ' | '.join(values) + ' |')
        lines.append('')
    (args.output_dir / 'candidate_score_audit_summary.md').write_text(
        '\n'.join(lines),
        encoding='utf-8',
    )
    print(json.dumps({'summary': str(summary_path)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
