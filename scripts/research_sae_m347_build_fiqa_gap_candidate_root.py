#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import random
from pathlib import Path
from typing import Any, Iterable, Sequence


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_CASES = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m346-fiqa-q96-gap-audit-v1'
    / 'm346_fiqa_q96_gap_cases.jsonl'
)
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
DEFAULT_FIQA_EMBEDDING_ROOT = RUNS_ROOT / 'm150-beir-full-pplx' / 'fiqa'
DEFAULT_FIQA_QUERY_FALLBACK_ROOTS = (
    RUNS_ROOT / 'ii42-m310b-official-roots-v1' / 'fiqa',
    RUNS_ROOT / 'ii42-m1000-official-unified-v1' / 'all-test' / 'fiqa',
    RUNS_ROOT / 'ii42-m1050-broad-atom-posting-terms-v1' / 'all-test' / 'fiqa',
)
DEFAULT_NO_REGRESSION_ROOT = (
    RUNS_ROOT / 'ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows'
)
DEFAULT_OUTPUT_ROOT = (
    RUNS_ROOT / 'ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a Stage-B candidate root for fiqa q96-good/q32-bad rows.',
    )
    parser.add_argument('--cases', type=Path, default=DEFAULT_CASES)
    parser.add_argument('--q96-rankings', type=Path, default=DEFAULT_Q96_RANKINGS)
    parser.add_argument('--q32-rankings', type=Path, default=DEFAULT_Q32_RANKINGS)
    parser.add_argument('--m341-rankings', type=Path, default=DEFAULT_M341_RANKINGS)
    parser.add_argument('--fiqa-embedding-root', type=Path, default=DEFAULT_FIQA_EMBEDDING_ROOT)
    parser.add_argument('--no-regression-root', type=Path, default=DEFAULT_NO_REGRESSION_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--policy', default='bm25_latent_bm25_score_fusion')
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--gap-row-weight', type=float, default=8.0)
    parser.add_argument('--no-regression-rows', type=int, default=512)
    parser.add_argument('--no-regression-weight', type=float, default=0.75)
    parser.add_argument('--seed', type=int, default=347)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row['query_id']): row for row in iter_jsonl(path)}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def ranking(row: dict[str, Any], key: str) -> list[tuple[str, float]]:
    return [(str(doc_id), float(score)) for doc_id, score in row.get(key) or []]


def score_map(row: dict[str, Any], key: str) -> dict[str, float]:
    return {doc_id: score for doc_id, score in ranking(row, key)}


def ordered_unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        item = str(item)
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def dataset_from_query_id(query_id: str) -> str:
    parts = str(query_id).split(':')
    if len(parts) >= 3 and parts[0] == 'beir15':
        return parts[1]
    return 'unknown'


def first_positive(labels: Sequence[float]) -> int | None:
    for index, value in enumerate(labels):
        if float(value) > 0.0:
            return index
    return None


def build_gap_row(
    case: dict[str, Any],
    *,
    q96: dict[str, Any],
    q32: dict[str, Any],
    m341: dict[str, Any],
    policy: str,
    candidate_k: int,
    row_weight: float,
) -> dict[str, Any] | None:
    query_id = str(case['query_id'])
    relevant = set(str(doc_id) for doc_id in case.get('relevant') or [])
    if not relevant:
        return None
    q96_policy = ranking(q96, policy)
    q32_policy = ranking(q32, policy)
    m341_policy = ranking(m341, policy)
    q96_bm25 = ranking(q96, 'bm25')
    candidate_doc_ids = ordered_unique(
        [
            doc_id
            for doc_id, _score in q96_policy[:100]
        ]
        + [
            doc_id
            for doc_id, _score in q32_policy[:100]
        ]
        + [
            doc_id
            for doc_id, _score in m341_policy[:100]
        ]
        + [
            doc_id
            for doc_id, _score in q96_bm25[:100]
        ]
        + sorted(relevant)
    )
    candidate_doc_ids = candidate_doc_ids[:candidate_k]
    labels = [1.0 if doc_id in relevant else 0.0 for doc_id in candidate_doc_ids]
    positive = first_positive(labels)
    if positive is None or positive >= candidate_k:
        return None
    q96_policy_scores = score_map(q96, policy)
    q96_bm25_scores = score_map(q96, 'bm25')
    q32_bm25_scores = score_map(q32, 'bm25')
    m341_bm25_scores = score_map(m341, 'bm25')
    dense_scores = [
        float(q96_policy_scores.get(doc_id, 0.0))
        for doc_id in candidate_doc_ids
    ]
    bm25_scores = [
        float(
            q96_bm25_scores.get(
                doc_id,
                q32_bm25_scores.get(doc_id, m341_bm25_scores.get(doc_id, 0.0)),
            ),
        )
        for doc_id in candidate_doc_ids
    ]
    return {
        'candidate_doc_ids': candidate_doc_ids,
        'labels': labels,
        'dense_scores': dense_scores,
        'bm25_scores': bm25_scores,
        'id': f'm347-fiqa-gap:{query_id}',
        'query_id': query_id,
        'row_category': 'fiqa_q96_gap',
        'row_weight': float(row_weight),
        'source_family': 'm346_fiqa_q96_gap_audit',
        'split': 'train',
        'm346_gap': {
            'm341_best_positive_rank': case.get('m341_best_positive_rank'),
            'm341_minus_q96_rank_delta': case.get('m341_minus_q96_rank_delta'),
            'q32_best_positive_rank': case.get('q32_best_positive_rank'),
            'q32_minus_q96_rank_delta': case.get('q32_minus_q96_rank_delta'),
            'q96_best_positive_rank': case.get('q96_best_positive_rank'),
        },
    }


def choose_no_regression_rows(
    root: Path,
    *,
    count: int,
    candidate_k: int,
    seed: int,
    row_weight: float,
) -> list[dict[str, Any]]:
    rows = []
    for row in iter_jsonl(root / 'candidate_rows.jsonl'):
        query_id = str(row.get('query_id'))
        dataset = dataset_from_query_id(query_id)
        if dataset == 'fiqa':
            continue
        if dataset not in {'nfcorpus', 'scifact'}:
            continue
        if len(row.get('candidate_doc_ids') or []) < candidate_k:
            continue
        labels = [float(value) for value in row.get('labels') or []]
        if first_positive(labels) is None:
            continue
        new_row = dict(row)
        new_row['candidate_doc_ids'] = list(row['candidate_doc_ids'][:candidate_k])
        new_row['labels'] = labels[:candidate_k]
        new_row['dense_scores'] = [
            float(value) for value in (row.get('dense_scores') or [])[:candidate_k]
        ]
        new_row['bm25_scores'] = [
            float(value) for value in (row.get('bm25_scores') or [])[:candidate_k]
        ]
        if len(new_row['dense_scores']) < candidate_k or len(new_row['bm25_scores']) < candidate_k:
            continue
        new_row['id'] = f"m347-no-regression:{new_row.get('id') or len(rows)}"
        new_row['row_category'] = f"no_regression_{dataset}_{row.get('row_category') or 'row'}"
        new_row['row_weight'] = float(row_weight)
        new_row['source_family'] = f"m347_no_regression:{row.get('source_family') or root.name}"
        rows.append(new_row)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max(0, int(count))]


def read_records_for_ids(
    paths: Sequence[Path],
    wanted: set[str],
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    if not wanted:
        return output
    for path in paths:
        if not path.is_file():
            continue
        for row in iter_jsonl(path):
            row_id = str(row.get('id'))
            if row_id not in wanted or row_id in output:
                continue
            if not row.get('embedding'):
                continue
            output[row_id] = row
            if len(output) >= len(wanted):
                return output
    return output


def query_embedding_paths(args: argparse.Namespace) -> list[Path]:
    roots = [
        args.fiqa_embedding_root,
        *DEFAULT_FIQA_QUERY_FALLBACK_ROOTS,
        args.no_regression_root,
    ]
    return [root / 'queries.jsonl' for root in roots]


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def main() -> int:
    args = parse_args()
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(
            f'output exists: {args.output_root}; pass --overwrite to replace',
        )
    args.output_root.mkdir(parents=True, exist_ok=True)

    cases = list(iter_jsonl(args.cases))
    q96 = read_jsonl_map(args.q96_rankings)
    q32 = read_jsonl_map(args.q32_rankings)
    m341 = read_jsonl_map(args.m341_rankings)

    gap_rows: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for case in cases:
        query_id = str(case['query_id'])
        if query_id not in q96 or query_id not in q32 or query_id not in m341:
            dropped['missing_ranking'] += 1
            continue
        row = build_gap_row(
            case,
            q96=q96[query_id],
            q32=q32[query_id],
            m341=m341[query_id],
            policy=str(args.policy),
            candidate_k=int(args.candidate_k),
            row_weight=float(args.gap_row_weight),
        )
        if row is None:
            dropped['unusable_gap_row'] += 1
            continue
        gap_rows.append(row)

    guard_rows = choose_no_regression_rows(
        args.no_regression_root,
        count=int(args.no_regression_rows),
        candidate_k=int(args.candidate_k),
        seed=int(args.seed),
        row_weight=float(args.no_regression_weight),
    )
    rows = gap_rows + guard_rows
    if not rows:
        raise RuntimeError('no rows produced')

    wanted_queries = {str(row['query_id']) for row in rows}
    wanted_docs = {
        str(doc_id)
        for row in rows
        for doc_id in row.get('candidate_doc_ids') or []
    }
    query_records = read_records_for_ids(
        query_embedding_paths(args),
        wanted_queries,
    )
    doc_records = read_records_for_ids(
        [
            args.fiqa_embedding_root / 'documents.jsonl',
            args.no_regression_root / 'documents.jsonl',
        ],
        wanted_docs,
    )
    missing_queries = sorted(wanted_queries - set(query_records))
    missing_docs = sorted(wanted_docs - set(doc_records))
    if missing_queries or missing_docs:
        write_json(
            args.output_root / 'm347_missing_embeddings.json',
            {
                'missing_doc_count': len(missing_docs),
                'missing_doc_ids_sample': missing_docs[:100],
                'missing_query_count': len(missing_queries),
                'missing_query_ids_sample': missing_queries[:100],
                'query_embedding_paths': [
                    str(path) for path in query_embedding_paths(args)
                ],
            },
        )
        raise RuntimeError(
            f'missing embeddings: queries={len(missing_queries)} docs={len(missing_docs)}',
        )

    write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)
    write_jsonl(
        args.output_root / 'queries.jsonl',
        [query_records[query_id] for query_id in sorted(wanted_queries)],
    )
    write_jsonl(
        args.output_root / 'documents.jsonl',
        [doc_records[doc_id] for doc_id in sorted(wanted_docs)],
    )

    category_counts = Counter(str(row.get('row_category')) for row in rows)
    dataset_counts = Counter(dataset_from_query_id(str(row['query_id'])) for row in rows)
    positive_positions = [
        int(first_positive([float(value) for value in row.get('labels') or []]) or 0)
        for row in rows
    ]
    summary = {
        'candidate_k': int(args.candidate_k),
        'category_counts': dict(sorted(category_counts.items())),
        'dataset_counts': dict(sorted(dataset_counts.items())),
        'dropped': dict(sorted(dropped.items())),
        'gap_rows': len(gap_rows),
        'no_regression_rows': len(guard_rows),
        'output_root': str(args.output_root),
        'positive_position_max': max(positive_positions),
        'positive_position_mean': sum(positive_positions) / len(positive_positions),
        'query_embedding_paths': [
            str(path) for path in query_embedding_paths(args)
        ],
        'query_count': len(wanted_queries),
        'doc_count': len(wanted_docs),
        'row_count': len(rows),
    }
    write_json(args.output_root / 'm347_fiqa_gap_candidate_root_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
