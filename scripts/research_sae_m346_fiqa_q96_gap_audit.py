#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Sequence


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_Q96_RANKINGS = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval'
    / 'fiqa'
    / 'eval'
    / 'm311_full_corpus_latent_bm25_rankings.jsonl'
)
DEFAULT_Q32_RANKINGS = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m332-a13-latest-q32d64-b2000-clean-ce-v1-full-corpus-eval'
    / 'fiqa'
    / 'eval'
    / 'm311_full_corpus_latent_bm25_rankings.jsonl'
)
DEFAULT_M341_RANKINGS = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m342-m341-rank010-best-full-corpus-eval'
    / 'fiqa'
    / 'eval'
    / 'm311_full_corpus_latent_bm25_rankings.jsonl'
)
DEFAULT_OUTPUT_ROOT = (
    RUNS_ROOT / 'ii42-rlt-sae-q1-m346-fiqa-q96-gap-audit-v1'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit fiqa queries where A13 q96 beats q32/M341 rankings.',
    )
    parser.add_argument('--q96-rankings', type=Path, default=DEFAULT_Q96_RANKINGS)
    parser.add_argument('--q32-rankings', type=Path, default=DEFAULT_Q32_RANKINGS)
    parser.add_argument('--m341-rankings', type=Path, default=DEFAULT_M341_RANKINGS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--policy', default='bm25_latent_bm25_score_fusion')
    parser.add_argument('--teacher-good-rank', type=int, default=20)
    parser.add_argument('--student-bad-rank', type=int, default=20)
    parser.add_argument('--min-rank-delta', type=int, default=10)
    parser.add_argument('--max-examples', type=int, default=200)
    return parser.parse_args()


def read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[str(row['query_id'])] = row
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def ranking(row: dict[str, Any], policy: str) -> list[tuple[str, float]]:
    if policy not in row:
        raise KeyError(f'missing policy {policy!r} for {row.get("query_id")}')
    return [(str(doc_id), float(score)) for doc_id, score in row[policy]]


def rank_by_doc(ranked: Sequence[tuple[str, float]]) -> dict[str, int]:
    return {doc_id: rank for rank, (doc_id, _score) in enumerate(ranked, start=1)}


def score_by_doc(ranked: Sequence[tuple[str, float]]) -> dict[str, float]:
    return {doc_id: float(score) for doc_id, score in ranked}


def best_positive_rank(
    ranked: Sequence[tuple[str, float]],
    relevant: set[str],
) -> int | None:
    for rank, (doc_id, _score) in enumerate(ranked, start=1):
        if doc_id in relevant:
            return rank
    return None


def positive_details(
    ranked: Sequence[tuple[str, float]],
    relevant: set[str],
) -> list[dict[str, Any]]:
    ranks = rank_by_doc(ranked)
    scores = score_by_doc(ranked)
    return [
        {
            'doc_id': doc_id,
            'rank': ranks.get(doc_id),
            'score': scores.get(doc_id),
        }
        for doc_id in sorted(relevant)
    ]


def top_false_positives(
    ranked: Sequence[tuple[str, float]],
    relevant: set[str],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for rank, (doc_id, score) in enumerate(ranked, start=1):
        if doc_id in relevant:
            continue
        output.append({'doc_id': doc_id, 'rank': rank, 'score': float(score)})
        if len(output) >= limit:
            break
    return output


def rank_value(rank: int | None, *, missing_rank: int) -> int:
    return int(rank if rank is not None else missing_rank)


def bucket(rank: int | None) -> str:
    if rank is None:
        return 'missing'
    if rank <= 1:
        return 'top1'
    if rank <= 3:
        return 'top3'
    if rank <= 10:
        return 'top10'
    if rank <= 20:
        return 'top20'
    if rank <= 100:
        return 'top100'
    return 'gt100'


def main() -> int:
    args = parse_args()
    q96 = read_jsonl_map(args.q96_rankings)
    q32 = read_jsonl_map(args.q32_rankings)
    m341 = read_jsonl_map(args.m341_rankings)
    common = sorted(set(q96) & set(q32) & set(m341))
    if not common:
        raise RuntimeError('no common query ids across rankings')

    cases: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()
    missing_rank = 10_000
    deltas_q32: list[int] = []
    deltas_m341: list[int] = []

    for query_id in common:
        q96_row = q96[query_id]
        q32_row = q32[query_id]
        m341_row = m341[query_id]
        relevant = set(str(doc_id) for doc_id in q96_row.get('relevant') or [])
        if not relevant:
            continue
        q96_ranked = ranking(q96_row, args.policy)
        q32_ranked = ranking(q32_row, args.policy)
        m341_ranked = ranking(m341_row, args.policy)
        q96_best = best_positive_rank(q96_ranked, relevant)
        q32_best = best_positive_rank(q32_ranked, relevant)
        m341_best = best_positive_rank(m341_ranked, relevant)
        counters[f'q96_{bucket(q96_best)}'] += 1
        counters[f'q32_{bucket(q32_best)}'] += 1
        counters[f'm341_{bucket(m341_best)}'] += 1
        q32_delta = rank_value(q32_best, missing_rank=missing_rank) - rank_value(
            q96_best,
            missing_rank=missing_rank,
        )
        m341_delta = rank_value(m341_best, missing_rank=missing_rank) - rank_value(
            q96_best,
            missing_rank=missing_rank,
        )
        deltas_q32.append(q32_delta)
        deltas_m341.append(m341_delta)
        q96_good = q96_best is not None and q96_best <= int(args.teacher_good_rank)
        q32_bad = (
            q32_best is None
            or q32_best > int(args.student_bad_rank)
            or q32_delta >= int(args.min_rank_delta)
        )
        m341_bad = (
            m341_best is None
            or m341_best > int(args.student_bad_rank)
            or m341_delta >= int(args.min_rank_delta)
        )
        if not (q96_good and (q32_bad or m341_bad)):
            continue
        cases.append({
            'query_id': query_id,
            'query_text': q96_row.get('query_text'),
            'relevant': sorted(relevant),
            'q96_best_positive_rank': q96_best,
            'q32_best_positive_rank': q32_best,
            'm341_best_positive_rank': m341_best,
            'q32_minus_q96_rank_delta': q32_delta,
            'm341_minus_q96_rank_delta': m341_delta,
            'q96_positive_details': positive_details(q96_ranked, relevant),
            'q32_positive_details': positive_details(q32_ranked, relevant),
            'm341_positive_details': positive_details(m341_ranked, relevant),
            'q96_top_false_positives': top_false_positives(
                q96_ranked,
                relevant,
                limit=10,
            ),
            'q32_top_false_positives': top_false_positives(
                q32_ranked,
                relevant,
                limit=10,
            ),
            'm341_top_false_positives': top_false_positives(
                m341_ranked,
                relevant,
                limit=10,
            ),
        })

    cases.sort(
        key=lambda row: (
            -max(
                int(row['q32_minus_q96_rank_delta']),
                int(row['m341_minus_q96_rank_delta']),
            ),
            int(row['q96_best_positive_rank']),
            str(row['query_id']),
        ),
    )
    selected = cases[: max(0, int(args.max_examples))]

    summary = {
        'case_count': len(cases),
        'common_queries': len(common),
        'config': {
            'max_examples': int(args.max_examples),
            'min_rank_delta': int(args.min_rank_delta),
            'm341_rankings': str(args.m341_rankings),
            'policy': str(args.policy),
            'q32_rankings': str(args.q32_rankings),
            'q96_rankings': str(args.q96_rankings),
            'student_bad_rank': int(args.student_bad_rank),
            'teacher_good_rank': int(args.teacher_good_rank),
        },
        'rank_buckets': dict(sorted(counters.items())),
        'rank_delta_means': {
            'q32_minus_q96': sum(deltas_q32) / len(deltas_q32),
            'm341_minus_q96': sum(deltas_m341) / len(deltas_m341),
        },
        'selected_examples': len(selected),
        'top_examples': selected[:25],
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / 'm346_fiqa_q96_gap_audit_summary.json', summary)
    with (args.output_root / 'm346_fiqa_q96_gap_cases.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')

    md_lines = [
        '# M346 Fiqa Q96 Gap Audit',
        '',
        f'Policy: `{args.policy}`',
        '',
        f'Common queries: {len(common)}',
        f'Gap cases: {len(cases)}',
        f'Selected examples: {len(selected)}',
        '',
        '## Rank Buckets',
        '',
        '| Bucket | Count |',
        '| --- | ---: |',
    ]
    for key, value in sorted(counters.items()):
        md_lines.append(f'| `{key}` | {value} |')
    md_lines.extend([
        '',
        '## Top Cases',
        '',
        '| Query | q96 | q32 | M341 | q32-q96 | M341-q96 | Text |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in selected[:50]:
        text = str(row.get('query_text') or '').replace('|', '\\|')
        if len(text) > 120:
            text = text[:117] + '...'
        md_lines.append(
            '| '
            + ' | '.join([
                f"`{row['query_id']}`",
                str(row['q96_best_positive_rank']),
                str(row['q32_best_positive_rank']),
                str(row['m341_best_positive_rank']),
                str(row['q32_minus_q96_rank_delta']),
                str(row['m341_minus_q96_rank_delta']),
                text,
            ])
            + ' |',
        )
    (args.output_root / 'm346_fiqa_q96_gap_audit.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
