#!/usr/bin/env python3
"""Audit qrels-free auxiliary teacher feasibility for P1.

M623 does not train a model.  It measures whether candidate teachers beyond
aligned dense top100 have enough signal to justify the next first-stage
posting-compiler objective.  Qrels labels are used only for evaluation of the
teacher candidates, not as teacher construction inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m620_atom_interaction_separability import dataset_from_gap_path
from audit_m620_atom_interaction_separability import gap_paths
from audit_m620_atom_interaction_separability import iter_jsonl
from audit_m620_atom_interaction_separability import rank_value


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_DENSE_ROOT = Path('runs/m608_p1p3_aligned_dense_rankings_shared15_v1')
DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m623_p1p3_auxiliary_teacher_feasibility_v1')

TOKEN_RE = re.compile(r'[a-z0-9]+')
STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'how',
    'in', 'is', 'it', 'of', 'on', 'or', 'that', 'the', 'this', 'to', 'was',
    'what', 'when', 'where', 'which', 'who', 'why', 'with',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M623 auxiliary teacher feasibility.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--teacher-k', default='100,200,500')
    parser.add_argument('--lexical-max-rank', type=int, default=500)
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.dense_root.exists():
        raise FileNotFoundError(args.dense_root)
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.lexical_max_rank <= args.top_k:
        raise ValueError('--lexical-max-rank must exceed --top-k')
    parse_ints(args.teacher_k)


def parse_ints(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not result:
        raise ValueError('expected at least one integer')
    if any(item <= 0 for item in result):
        raise ValueError('integer list must be positive')
    return result


def tokenize(text: str) -> set[str]:
    return {
        token
        for token in TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in STOPWORDS
    }


def positive(row: dict[str, Any]) -> bool:
    try:
        return int(row.get('label') or 0) > 0
    except (TypeError, ValueError):
        return False


def fused_rank(row: dict[str, Any]) -> int | None:
    return rank_value(row, 'fused_rank')


def window_rank(row: dict[str, Any], *, max_rank: int) -> bool:
    rank = fused_rank(row)
    return rank is not None and rank <= max_rank


def dense_doc_ids(row: dict[str, Any]) -> list[str]:
    for key in ('doc_ids', 'dense_doc_ids'):
        values = row.get(key)
        if isinstance(values, list):
            return [str(value) for value in values]
    ranking = row.get('ranking')
    if isinstance(ranking, list):
        if ranking and isinstance(ranking[0], dict):
            return [
                str(item['doc_id'])
                for item in ranking
                if isinstance(item, dict) and item.get('doc_id') is not None
            ]
        return [str(value) for value in ranking]
    return []


def load_dense_rankings(path: Path, *, top_k: int) -> dict[str, set[str]]:
    result = {}
    if not path.exists():
        return result
    for row in iter_jsonl(path):
        query_id = row.get('query_id')
        if query_id is None:
            continue
        result[str(query_id)] = set(dense_doc_ids(row)[:top_k])
    return result


def load_texts(path: Path, *, ids: set[str]) -> dict[str, str]:
    result = {}
    if not path.exists() or not ids:
        return result
    for row in iter_jsonl(path):
        row_id = row.get('id')
        if not isinstance(row_id, str) or row_id not in ids:
            continue
        result[row_id] = str(row.get('text') or '')
        if len(result) == len(ids):
            break
    return result


def idf_from_token_sets(token_sets: Iterable[set[str]]) -> dict[str, float]:
    counts: Counter[str] = Counter()
    total = 0
    for tokens in token_sets:
        total += 1
        counts.update(tokens)
    if total == 0:
        return {}
    return {
        token: math.log((1.0 + total) / (1.0 + count)) + 1.0
        for token, count in counts.items()
    }


def lexical_score(
    *,
    doc_tokens: set[str],
    idf: dict[str, float],
    query_tokens: set[str],
) -> tuple[float, float]:
    if not doc_tokens or not query_tokens:
        return 0.0, 0.0
    overlap = doc_tokens & query_tokens
    overlap_weight = sum(idf.get(token, 1.0) for token in overlap)
    query_weight = sum(idf.get(token, 1.0) for token in query_tokens)
    union = doc_tokens | query_tokens
    union_weight = sum(idf.get(token, 1.0) for token in union)
    coverage = overlap_weight / query_weight if query_weight > 0.0 else 0.0
    jaccard = overlap_weight / union_weight if union_weight > 0.0 else 0.0
    return coverage, jaccard


def group_rows(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get('candidate_present') is False:
            continue
        query_id = row.get('query_id')
        doc_id = row.get('doc_id')
        if query_id is None or doc_id is None:
            continue
        grouped[str(query_id)].append(row)
    return grouped


def top_by_field(
    rows: list[dict[str, Any]],
    *,
    field: str,
    k: int,
) -> set[str]:
    selected = []
    for row in rows:
        rank = rank_value(row, field)
        if rank is not None and rank <= k:
            selected.append(str(row['doc_id']))
    return set(selected)


def top_by_lexical(
    rows: list[dict[str, Any]],
    *,
    k: int,
    score_key: str,
) -> set[str]:
    ranked = sorted(
        [
            row
            for row in rows
            if float(row.get(score_key) or 0.0) > 0.0
        ],
        key=lambda row: (
            -float(row.get(score_key) or 0.0),
            fused_rank(row) or 1_000_000_000,
            str(row['doc_id']),
        ),
    )
    return {str(row['doc_id']) for row in ranked[:k]}


def intersect_sets(
    *sets_by_query: dict[str, set[str]],
) -> dict[str, set[str]]:
    query_ids = set().union(*(set(items) for items in sets_by_query))
    result = {}
    for query_id in query_ids:
        values = None
        for items in sets_by_query:
            current = items.get(query_id, set())
            values = set(current) if values is None else values & current
        result[query_id] = values or set()
    return result


def under_ranked_dense_miss(
    row: dict[str, Any],
    *,
    dense_hits: set[str],
    top_k: int,
) -> bool:
    rank = fused_rank(row)
    return (
        positive(row)
        and rank is not None
        and rank > top_k
        and str(row['doc_id']) not in dense_hits
    )


def evaluate_teacher(
    *,
    dense_by_query: dict[str, set[str]],
    grouped: dict[str, list[dict[str, Any]]],
    selected_by_query: dict[str, set[str]],
    top_k: int,
) -> dict[str, float]:
    stats: Counter[str] = Counter()
    for query_id, rows in grouped.items():
        selected = selected_by_query.get(query_id, set())
        dense_hits = dense_by_query.get(query_id, set())
        for row in rows:
            doc_id = str(row['doc_id'])
            is_selected = doc_id in selected
            is_positive = positive(row)
            rank = fused_rank(row)
            outside_topk = rank is None or rank > top_k
            is_under_dense_miss = under_ranked_dense_miss(
                row,
                dense_hits=dense_hits,
                top_k=top_k,
            )
            if is_positive:
                stats['candidate_positive'] += 1
            if is_under_dense_miss:
                stats['under_ranked_dense_miss_positive'] += 1
            if not is_selected:
                continue
            stats['selected'] += 1
            if is_positive:
                stats['selected_positive'] += 1
            else:
                stats['selected_negative'] += 1
            if outside_topk:
                stats['selected_outside_topk'] += 1
                if is_positive:
                    stats['selected_outside_topk_positive'] += 1
                else:
                    stats['selected_outside_topk_negative'] += 1
            if is_under_dense_miss:
                stats['selected_under_ranked_dense_miss_positive'] += 1

    selected = stats['selected']
    selected_outside = stats['selected_outside_topk']
    candidate_positive = stats['candidate_positive']
    under_dense_miss = stats['under_ranked_dense_miss_positive']
    return {
        'candidate_positive': float(candidate_positive),
        'positive_recall_in_candidates': (
            stats['selected_positive'] / candidate_positive
            if candidate_positive else 0.0
        ),
        'selected': float(selected),
        'selected_negative': float(stats['selected_negative']),
        'selected_outside_topk': float(selected_outside),
        'selected_outside_topk_negative': float(
            stats['selected_outside_topk_negative'],
        ),
        'selected_outside_topk_positive': float(
            stats['selected_outside_topk_positive'],
        ),
        'selected_outside_topk_precision': (
            stats['selected_outside_topk_positive'] / selected_outside
            if selected_outside else 0.0
        ),
        'selected_positive': float(stats['selected_positive']),
        'selected_precision': (
            stats['selected_positive'] / selected if selected else 0.0
        ),
        'selected_under_ranked_dense_miss_positive': float(
            stats['selected_under_ranked_dense_miss_positive'],
        ),
        'under_ranked_dense_miss_coverage': (
            stats['selected_under_ranked_dense_miss_positive']
            / under_dense_miss
            if under_dense_miss else 0.0
        ),
        'under_ranked_dense_miss_positive': float(under_dense_miss),
    }


def process_dataset(
    *,
    args: argparse.Namespace,
    dataset: str,
    gap_path: Path,
) -> dict[str, Any]:
    grouped = group_rows(iter_jsonl(gap_path))
    dense_by_query = load_dense_rankings(
        args.dense_root / dataset / 'dense_rankings.jsonl',
        top_k=args.top_k,
    )
    query_ids = set(grouped)
    doc_ids = {
        str(row['doc_id'])
        for rows in grouped.values()
        for row in rows
        if window_rank(row, max_rank=args.lexical_max_rank)
    }
    dataset_root = args.atom_root / dataset
    query_texts = load_texts(
        dataset_root / 'queries.p1_atoms.jsonl',
        ids=query_ids,
    )
    doc_texts = load_texts(
        dataset_root / 'documents.p1_atoms.jsonl',
        ids=doc_ids,
    )
    query_tokens = {
        query_id: tokenize(text)
        for query_id, text in query_texts.items()
    }
    doc_tokens = {
        doc_id: tokenize(text)
        for doc_id, text in doc_texts.items()
    }
    idf = idf_from_token_sets(doc_tokens.values())
    for query_id, rows in grouped.items():
        q_tokens = query_tokens.get(query_id, set())
        for row in rows:
            doc_id = str(row['doc_id'])
            if doc_id not in doc_tokens or not q_tokens:
                row['_m623_lexical_coverage'] = 0.0
                row['_m623_lexical_jaccard'] = 0.0
                continue
            coverage, jaccard = lexical_score(
                doc_tokens=doc_tokens[doc_id],
                idf=idf,
                query_tokens=q_tokens,
            )
            row['_m623_lexical_coverage'] = coverage
            row['_m623_lexical_jaccard'] = jaccard

    teacher_results = {}
    for k in parse_ints(args.teacher_k):
        bm25_top = {
            query_id: top_by_field(rows, field='bm25_rank', k=k)
            for query_id, rows in grouped.items()
        }
        dense_top = {
            query_id: set(docs)
            for query_id, docs in dense_by_query.items()
        }
        lexical_coverage_top = {
            query_id: top_by_lexical(
                rows,
                k=k,
                score_key='_m623_lexical_coverage',
            )
            for query_id, rows in grouped.items()
        }
        lexical_jaccard_top = {
            query_id: top_by_lexical(
                rows,
                k=k,
                score_key='_m623_lexical_jaccard',
            )
            for query_id, rows in grouped.items()
        }
        p1_top = {
            query_id: top_by_field(rows, field='p1_rank', k=k)
            for query_id, rows in grouped.items()
        }
        teacher_sets = {
            f'bm25_top{k}': bm25_top,
            f'bm25_x_lexcov_top{k}': intersect_sets(
                bm25_top,
                lexical_coverage_top,
            ),
            f'bm25_x_p1_top{k}': intersect_sets(bm25_top, p1_top),
            f'dense_top{min(k, args.top_k)}': dense_top,
            f'lexical_coverage_top{k}': lexical_coverage_top,
            f'lexical_jaccard_top{k}': lexical_jaccard_top,
            f'p1_top{k}': p1_top,
            f'p1_x_bm25_x_lexcov_top{k}': intersect_sets(
                p1_top,
                bm25_top,
                lexical_coverage_top,
            ),
            f'p1_x_lexcov_top{k}': intersect_sets(
                p1_top,
                lexical_coverage_top,
            ),
        }
        for name, selected_by_query in teacher_sets.items():
            teacher_results[name] = evaluate_teacher(
                dense_by_query=dense_by_query,
                grouped=grouped,
                selected_by_query=selected_by_query,
                top_k=args.top_k,
            )

    counts = Counter()
    for query_id, rows in grouped.items():
        dense_hits = dense_by_query.get(query_id, set())
        for row in rows:
            if positive(row):
                counts['candidate_positive'] += 1
            if under_ranked_dense_miss(
                row,
                dense_hits=dense_hits,
                top_k=args.top_k,
            ):
                counts['under_ranked_dense_miss_positive'] += 1
    return {
        'candidate_positive': counts['candidate_positive'],
        'doc_texts_loaded': len(doc_texts),
        'query_count': len(grouped),
        'query_texts_loaded': len(query_texts),
        'teacher_results': teacher_results,
        'under_ranked_dense_miss_positive': (
            counts['under_ranked_dense_miss_positive']
        ),
    }


def macro_teacher_summary(
    datasets: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for payload in datasets.values():
        for teacher, row in payload['teacher_results'].items():
            grouped[teacher].append(row)
    result = {}
    for teacher, rows in grouped.items():
        result[teacher] = {}
        for key in (
            'positive_recall_in_candidates',
            'selected_outside_topk_precision',
            'selected_precision',
            'under_ranked_dense_miss_coverage',
        ):
            values = [float(row[key]) for row in rows]
            result[teacher][key] = sum(values) / len(values) if values else 0.0
        for key in (
            'selected',
            'selected_outside_topk_positive',
            'selected_under_ranked_dense_miss_positive',
            'under_ranked_dense_miss_positive',
        ):
            result[teacher][key] = sum(float(row[key]) for row in rows)
    return result


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M623 / Auxiliary Teacher Feasibility Audit',
        '',
        'Status: diagnostic completed; no training launched.',
        '',
        '## Macro Teacher Summary',
        '',
        (
            '| Teacher | Under-ranked dense-miss coverage | '
            'Selected precision | Outside-top100 precision | '
            'Positive recall in candidates |'
        ),
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    rows = sorted(
        payload['macro_teacher_summary'].items(),
        key=lambda item: (
            item[1]['under_ranked_dense_miss_coverage'],
            item[1]['selected_outside_topk_precision'],
        ),
        reverse=True,
    )
    for teacher, row in rows:
        lines.append(
            f"| `{teacher}` | "
            f"{row['under_ranked_dense_miss_coverage']:.6f} | "
            f"{row['selected_precision']:.6f} | "
            f"{row['selected_outside_topk_precision']:.6f} | "
            f"{row['positive_recall_in_candidates']:.6f} |"
        )
    lines.extend([
        '',
        '## Dataset Coverage',
        '',
        '| Dataset | Queries | Candidate positives | Under-ranked dense-miss positives | Query texts | Doc texts |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in sorted(payload['datasets'].items()):
        lines.append(
            f"| `{dataset}` | {row['query_count']} | "
            f"{row['candidate_positive']} | "
            f"{row['under_ranked_dense_miss_positive']} | "
            f"{row['query_texts_loaded']} | {row['doc_texts_loaded']} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm623_auxiliary_teacher_feasibility.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm623_auxiliary_teacher_feasibility.md'
    )
    datasets = {}
    for path in gap_paths(args.gap_root):
        dataset = dataset_from_gap_path(path)
        if not (args.atom_root / dataset).exists():
            continue
        datasets[dataset] = process_dataset(
            args=args,
            dataset=dataset,
            gap_path=path,
        )
    payload = {
        'config': {
            'atom_root': str(args.atom_root),
            'dense_root': str(args.dense_root),
            'gap_root': str(args.gap_root),
            'lexical_max_rank': args.lexical_max_rank,
            'teacher_k': parse_ints(args.teacher_k),
            'top_k': args.top_k,
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'macro_teacher_summary': macro_teacher_summary(datasets),
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'dataset_count': len(payload['datasets']),
        'output_root': str(args.output_root),
        'teacher_count': len(payload['macro_teacher_summary']),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
