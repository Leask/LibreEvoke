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
    / 'ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1'
    / 'm346_fiqa_q96_gap_cases.jsonl'
)
DEFAULT_Q96_RANKINGS = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1-full-corpus-eval'
    / 'fiqa'
    / 'eval'
    / 'm311_full_corpus_latent_bm25_rankings.jsonl'
)
DEFAULT_M369_RANKINGS = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m369-m367-noharm-best-full-corpus-eval-v1'
    / 'fiqa'
    / 'eval'
    / 'm311_full_corpus_latent_bm25_rankings.jsonl'
)
DEFAULT_M374_RANKINGS = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m374-m367-noharm-step500-full-corpus-eval-v1'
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
    RUNS_ROOT / 'ii42-rlt-sae-q1-m383-current-gap-v2-allpolicies-v1-candidate-rows'
)
FUSION_POLICY = 'bm25_latent_bm25_score_fusion'
PREVIOUS_SHORT_QUERY_IDS = {
    'beir15:fiqa:q:7674',
    'beir15:fiqa:q:7992',
    'beir15:fiqa:q:4955',
    'beir15:fiqa:q:672',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build current-gap fiqa candidate root v2 with full policy union fill.',
    )
    parser.add_argument('--cases', type=Path, default=DEFAULT_CASES)
    parser.add_argument('--q96-rankings', type=Path, default=DEFAULT_Q96_RANKINGS)
    parser.add_argument('--m369-rankings', type=Path, default=DEFAULT_M369_RANKINGS)
    parser.add_argument('--m374-rankings', type=Path, default=DEFAULT_M374_RANKINGS)
    parser.add_argument('--fiqa-embedding-root', type=Path, default=DEFAULT_FIQA_EMBEDDING_ROOT)
    parser.add_argument('--no-regression-root', type=Path, default=DEFAULT_NO_REGRESSION_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--gap-row-weight', type=float, default=8.0)
    parser.add_argument('--no-regression-rows', type=int, default=512)
    parser.add_argument('--no-regression-weight', type=float, default=0.75)
    parser.add_argument('--seed', type=int, default=383)
    parser.add_argument('--pad-short-gap-rows', action='store_true')
    parser.add_argument('--padding-doc-root', type=Path, default=None)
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


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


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


def is_ranking_pairs(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    first = value[0]
    return (
        isinstance(first, (list, tuple))
        and len(first) >= 2
        and isinstance(first[0], str)
    )


def ranking_policy_keys(row: dict[str, Any]) -> list[str]:
    preferred = [
        FUSION_POLICY,
        'bm25',
        'bm25_latent_bm25_rrf',
        'latent_bm25',
    ]
    available = [key for key, value in row.items() if is_ranking_pairs(value)]
    output = [key for key in preferred if key in available]
    output.extend(key for key in available if key not in output)
    return output


def ranking(row: dict[str, Any], key: str) -> list[tuple[str, float]]:
    output: list[tuple[str, float]] = []
    for item in row.get(key) or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        output.append((str(item[0]), float(item[1])))
    return output


def score_map(row: dict[str, Any], key: str) -> dict[str, float]:
    return {doc_id: score for doc_id, score in ranking(row, key)}


def ranking_union_docs(
    sources: Sequence[tuple[str, dict[str, Any]]],
) -> tuple[list[str], dict[str, list[str]]]:
    docs: list[str] = []
    keys_by_source: dict[str, list[str]] = {}
    for source_name, source_row in sources:
        keys = ranking_policy_keys(source_row)
        keys_by_source[source_name] = keys
        for key in keys:
            docs.extend(doc_id for doc_id, _score in ranking(source_row, key))
    return ordered_unique(docs), keys_by_source


def truncate_with_relevant(
    docs: Sequence[str],
    relevant: set[str],
    candidate_k: int,
) -> tuple[list[str], int]:
    candidate_doc_ids = ordered_unique([*docs, *sorted(relevant)])
    if len(candidate_doc_ids) <= candidate_k:
        return candidate_doc_ids, 0

    truncated = candidate_doc_ids[:candidate_k]
    inserted = 0
    for doc_id in sorted(relevant):
        if doc_id in truncated:
            continue
        replaced = False
        for index in range(len(truncated) - 1, -1, -1):
            if truncated[index] in relevant:
                continue
            truncated[index] = doc_id
            inserted += 1
            replaced = True
            break
        if not replaced:
            break
    return truncated, inserted


def case_rank_payload(case: dict[str, Any]) -> dict[str, Any]:
    return {
        'm369_best_positive_rank': case.get('q32_best_positive_rank'),
        'm369_minus_q96_rank_delta': case.get('q32_minus_q96_rank_delta'),
        'm374_best_positive_rank': case.get('m341_best_positive_rank'),
        'm374_minus_q96_rank_delta': case.get('m341_minus_q96_rank_delta'),
        'q96_best_positive_rank': case.get('q96_best_positive_rank'),
        'raw_m341_best_positive_rank': case.get('m341_best_positive_rank'),
        'raw_q32_best_positive_rank': case.get('q32_best_positive_rank'),
    }


def build_gap_row(
    case: dict[str, Any],
    *,
    q96: dict[str, Any],
    m369: dict[str, Any],
    m374: dict[str, Any],
    candidate_k: int,
    row_weight: float,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    query_id = str(case['query_id'])
    relevant = set(str(doc_id) for doc_id in case.get('relevant') or [])
    relevant.update(str(doc_id) for doc_id in q96.get('relevant') or [])
    if not relevant:
        return None, {'query_id': query_id, 'reason': 'no_relevant'}

    union_docs, keys_by_source = ranking_union_docs(
        [
            ('q96_teacher', q96),
            ('m369_m367_best', m369),
            ('m374_m367_step500', m374),
        ],
    )
    candidate_doc_ids, positive_insertions = truncate_with_relevant(
        union_docs,
        relevant,
        candidate_k,
    )
    labels = [1.0 if doc_id in relevant else 0.0 for doc_id in candidate_doc_ids]
    positive = first_positive(labels)

    q96_fusion_scores = score_map(q96, FUSION_POLICY)
    q96_bm25_scores = score_map(q96, 'bm25')
    m369_bm25_scores = score_map(m369, 'bm25')
    m374_bm25_scores = score_map(m374, 'bm25')
    dense_scores = [
        float(q96_fusion_scores.get(doc_id, 0.0))
        for doc_id in candidate_doc_ids
    ]
    bm25_scores = [
        float(
            q96_bm25_scores.get(
                doc_id,
                m369_bm25_scores.get(doc_id, m374_bm25_scores.get(doc_id, 0.0)),
            ),
        )
        for doc_id in candidate_doc_ids
    ]
    candidate_count = len(candidate_doc_ids)
    row = {
        'bm25_scores': bm25_scores,
        'candidate_doc_ids': candidate_doc_ids,
        'dense_scores': dense_scores,
        'id': f'm383-current-gap-v2:{query_id}',
        'labels': labels,
        'm376_current_gap': case_rank_payload(case),
        'm383_policy_keys_by_source': keys_by_source,
        'm383_positive_insertions_after_truncate': positive_insertions,
        'm383_union_doc_count': len(union_docs),
        'query_id': query_id,
        'query_text': case.get('query_text') or q96.get('query_text'),
        'row_category': 'fiqa_q96_gap',
        'row_weight': float(row_weight),
        'source_family': 'm383_current_gap_v2_all_policy_union',
        'split': 'train',
        'was_short_candidate_under_160': candidate_count < candidate_k,
    }
    detail = {
        'candidate_count': candidate_count,
        'first_positive_position': positive,
        'm369_rank': case.get('q32_best_positive_rank'),
        'm374_rank': case.get('m341_best_positive_rank'),
        'positive_count': sum(1 for value in labels if value > 0.0),
        'positive_insertions_after_truncate': positive_insertions,
        'q96_rank': case.get('q96_best_positive_rank'),
        'query_id': query_id,
        'query_text': row['query_text'],
        'shortfall': max(0, candidate_k - candidate_count),
        'union_doc_count': len(union_docs),
    }
    return row, detail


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
        new_row['id'] = f"m383-no-regression:{new_row.get('id') or len(rows)}"
        new_row['row_category'] = f"no_regression_{dataset}_{row.get('row_category') or 'row'}"
        new_row['row_weight'] = float(row_weight)
        new_row['source_family'] = f"m383_no_regression:{row.get('source_family') or root.name}"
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


def padding_doc_root(args: argparse.Namespace) -> Path:
    return args.padding_doc_root or args.fiqa_embedding_root


def read_padding_doc_ids(root: Path) -> list[str]:
    path = root / 'documents.jsonl'
    output: list[str] = []
    for row in iter_jsonl(path):
        doc_id = str(row.get('id') or '')
        if not doc_id:
            continue
        if not row.get('embedding'):
            continue
        output.append(doc_id)
    if not output:
        raise RuntimeError(f'no padding docs found in {path}')
    return output


def pad_gap_rows(
    gap_rows: Sequence[dict[str, Any]],
    gap_details: Sequence[dict[str, Any]],
    *,
    padding_doc_ids: Sequence[str],
    candidate_k: int,
) -> tuple[int, int]:
    details_by_query = {
        str(detail.get('query_id')): detail
        for detail in gap_details
        if detail.get('query_id') is not None
    }
    padded_rows = 0
    padding_added_total = 0
    for row in gap_rows:
        candidate_doc_ids = list(row.get('candidate_doc_ids') or [])
        needed = int(candidate_k) - len(candidate_doc_ids)
        detail = details_by_query.get(str(row.get('query_id')))
        if detail is not None:
            detail['candidate_count_before_padding'] = len(candidate_doc_ids)
            detail['shortfall_before_padding'] = max(0, needed)
            detail['padding_added'] = 0
            detail['was_padded'] = False
        if needed <= 0:
            continue

        labels = [float(value) for value in row.get('labels') or []]
        relevant = {
            doc_id
            for doc_id, label in zip(candidate_doc_ids, labels)
            if float(label) > 0.0
        }
        existing = set(candidate_doc_ids)
        added: list[str] = []
        for doc_id in padding_doc_ids:
            doc_id = str(doc_id)
            if doc_id in existing:
                continue
            if doc_id in relevant:
                continue
            added.append(doc_id)
            existing.add(doc_id)
            if len(added) >= needed:
                break
        if len(added) < needed:
            raise RuntimeError(
                f"not enough padding docs for {row.get('query_id')}: "
                f'needed={needed} added={len(added)}',
            )

        row['candidate_doc_ids'] = candidate_doc_ids + added
        row['labels'] = labels + [0.0] * len(added)
        row['dense_scores'] = [
            float(value) for value in row.get('dense_scores') or []
        ] + [0.0] * len(added)
        row['bm25_scores'] = [
            float(value) for value in row.get('bm25_scores') or []
        ] + [0.0] * len(added)
        row['m384_padding_added'] = len(added)
        row['m384_padding_doc_ids'] = added
        row['m384_padded_from_candidate_count'] = len(candidate_doc_ids)
        padded_rows += 1
        padding_added_total += len(added)

        if detail is not None:
            detail['candidate_count'] = len(row['candidate_doc_ids'])
            detail['padding_added'] = len(added)
            detail['shortfall'] = max(0, candidate_k - len(row['candidate_doc_ids']))
            detail['was_padded'] = True
    return padded_rows, padding_added_total


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def max_or_none(values: Sequence[float]) -> float | None:
    return float(max(values)) if values else None


def min_or_none(values: Sequence[float]) -> float | None:
    return float(min(values)) if values else None


def row_maxes(rows: Sequence[dict[str, Any]], key: str) -> list[float]:
    output: list[float] = []
    for row in rows:
        values = [float(value) for value in row.get(key) or []]
        if values:
            output.append(max(values))
    return output


def main() -> int:
    args = parse_args()
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(
            f'output exists: {args.output_root}; pass --overwrite to replace',
        )
    args.output_root.mkdir(parents=True, exist_ok=True)

    cases = list(iter_jsonl(args.cases))
    q96 = read_jsonl_map(args.q96_rankings)
    m369 = read_jsonl_map(args.m369_rankings)
    m374 = read_jsonl_map(args.m374_rankings)

    gap_rows: list[dict[str, Any]] = []
    gap_details: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for case in cases:
        query_id = str(case['query_id'])
        if query_id not in q96 or query_id not in m369 or query_id not in m374:
            dropped['missing_ranking'] += 1
            gap_details.append({'query_id': query_id, 'reason': 'missing_ranking'})
            continue
        row, detail = build_gap_row(
            case,
            q96=q96[query_id],
            m369=m369[query_id],
            m374=m374[query_id],
            candidate_k=int(args.candidate_k),
            row_weight=float(args.gap_row_weight),
        )
        gap_details.append(detail)
        if row is None:
            dropped[str(detail.get('reason') or 'unusable_gap_row')] += 1
            continue
        gap_rows.append(row)

    padding_enabled = bool(args.pad_short_gap_rows)
    padded_gap_rows = 0
    padding_added_total = 0
    resolved_padding_doc_root = padding_doc_root(args)
    if padding_enabled:
        padding_doc_ids = read_padding_doc_ids(resolved_padding_doc_root)
        padded_gap_rows, padding_added_total = pad_gap_rows(
            gap_rows,
            gap_details,
            padding_doc_ids=padding_doc_ids,
            candidate_k=int(args.candidate_k),
        )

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
    query_records = read_records_for_ids(query_embedding_paths(args), wanted_queries)
    doc_records = read_records_for_ids(
        [
            args.fiqa_embedding_root / 'documents.jsonl',
            args.no_regression_root / 'documents.jsonl',
        ],
        wanted_docs,
    )
    missing_queries = sorted(wanted_queries - set(query_records))
    missing_docs = sorted(wanted_docs - set(doc_records))
    embedding_scan = {
        'missing_doc_count': len(missing_docs),
        'missing_doc_ids_sample': missing_docs[:100],
        'missing_query_count': len(missing_queries),
        'missing_query_ids_sample': missing_queries[:100],
        'query_embedding_paths': [str(path) for path in query_embedding_paths(args)],
    }
    if missing_queries or missing_docs:
        write_json(args.output_root / 'm383_missing_embeddings.json', embedding_scan)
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
    gap_candidate_counts = [len(row.get('candidate_doc_ids') or []) for row in gap_rows]
    original_shortfall_details = [
        detail
        for detail in gap_details
        if int(detail.get('shortfall_before_padding') or 0) > 0
    ]
    shortfall_details = [
        detail
        for detail in gap_details
        if int(detail.get('shortfall') or 0) > 0
    ]
    previous_short_rows = [
        detail
        for detail in gap_details
        if str(detail.get('query_id')) in PREVIOUS_SHORT_QUERY_IDS
    ]
    positive_positions = [
        int(first_positive([float(value) for value in row.get('labels') or []]) or 0)
        for row in rows
    ]
    gap_dense_maxes = row_maxes(gap_rows, 'dense_scores')
    all_dense_maxes = row_maxes(rows, 'dense_scores')
    all_bm25_maxes = row_maxes(rows, 'bm25_scores')
    summary = {
        'bm25_score_sanity': {
            'all_bm25_max_max': max_or_none(all_bm25_maxes),
            'gap_bm25_max_max': max_or_none(row_maxes(gap_rows, 'bm25_scores')),
        },
        'candidate_k': int(args.candidate_k),
        'category_counts': dict(sorted(category_counts.items())),
        'dataset_counts': dict(sorted(dataset_counts.items())),
        'dense_score_sanity': {
            'all_dense_max_max': max_or_none(all_dense_maxes),
            'gap_dense_max_max': max_or_none(gap_dense_maxes),
            'gap_dense_max_mean': mean(gap_dense_maxes),
            'gap_dense_max_min': min_or_none(gap_dense_maxes),
        },
        'doc_count': len(wanted_docs),
        'dropped': dict(sorted(dropped.items())),
        'embedding_scan': embedding_scan,
        'gap_candidate_count_max': max(gap_candidate_counts) if gap_candidate_counts else None,
        'gap_candidate_count_mean': mean([float(value) for value in gap_candidate_counts]),
        'gap_candidate_count_min': min(gap_candidate_counts) if gap_candidate_counts else None,
        'gap_details': gap_details,
        'gap_positive_insertions_after_truncate': sum(
            int(detail.get('positive_insertions_after_truncate') or 0)
            for detail in gap_details
        ),
        'gap_rows': len(gap_rows),
        'gap_shortfall_count': len(shortfall_details),
        'gap_shortfall_details': shortfall_details,
        'no_regression_rows': len(guard_rows),
        'original_gap_shortfall_count': len(original_shortfall_details),
        'original_gap_shortfall_details': original_shortfall_details,
        'output_root': str(args.output_root),
        'padded_gap_rows': padded_gap_rows,
        'padding_added_total': padding_added_total,
        'padding_doc_root': str(resolved_padding_doc_root),
        'padding_enabled': padding_enabled,
        'positive_position_max': max(positive_positions),
        'positive_position_mean': sum(positive_positions) / len(positive_positions),
        'previous_short_rows_candidate_counts': previous_short_rows,
        'query_count': len(wanted_queries),
        'query_embedding_paths': [str(path) for path in query_embedding_paths(args)],
        'row_count': len(rows),
    }
    write_json(args.output_root / 'm383_current_gap_candidate_root_v2_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
