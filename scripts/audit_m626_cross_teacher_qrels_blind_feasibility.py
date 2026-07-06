#!/usr/bin/env python3
"""Audit M626 qrels-blind cross-teacher feasibility.

M626 is a teacher-source audit, not an admission policy and not a training
run.  It scores a deterministic, qrels-blind balanced query sample with a
cross-encoder, then evaluates whether cross-teacher and consensus selections
have enough qrels-side precision/coverage to justify a later first-stage
posting-compiler objective.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m620_atom_interaction_separability import dataset_from_gap_path
from audit_m620_atom_interaction_separability import gap_paths
from audit_m620_atom_interaction_separability import iter_jsonl
from audit_m620_atom_interaction_separability import rank_value
from audit_m623_auxiliary_teacher_feasibility import evaluate_teacher
from audit_m623_auxiliary_teacher_feasibility import lexical_score
from audit_m623_auxiliary_teacher_feasibility import load_dense_rankings
from audit_m623_auxiliary_teacher_feasibility import load_texts
from audit_m623_auxiliary_teacher_feasibility import tokenize
from probe_m625_cross_encoder_teacher_admission import CrossEncoderScorer


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_DENSE_ROOT = Path('runs/m608_p1p3_aligned_dense_rankings_shared15_v1')
DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')
DEFAULT_OUTPUT_ROOT = (
    Path('runs/m626_p1p3_cross_teacher_qrels_blind_feasibility_v1')
)

SUMMARY_KEYS = (
    'positive_recall_in_candidates',
    'selected_outside_topk_precision',
    'selected_precision',
    'under_ranked_dense_miss_coverage',
)
COUNT_KEYS = (
    'selected',
    'selected_outside_topk',
    'selected_outside_topk_positive',
    'selected_under_ranked_dense_miss_positive',
    'under_ranked_dense_miss_positive',
)


class PairScorer(Protocol):
    def predict(
        self,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int,
    ) -> list[float]:
        ...


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M626 qrels-blind cross-teacher feasibility.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument(
        '--model-name',
        default='cross-encoder/ms-marco-MiniLM-L6-v2',
    )
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-queries-per-dataset', type=int, default=12)
    parser.add_argument('--max-pairs', type=int, default=12000)
    parser.add_argument('--max-rank', type=int, default=500)
    parser.add_argument(
        '--query-selection',
        choices=('first', 'stride'),
        default='stride',
    )
    parser.add_argument('--teacher-k', default='10,25,50')
    parser.add_argument('--support-k', default='100,200,500')
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not result:
        raise ValueError('expected at least one integer')
    if any(item <= 0 for item in result):
        raise ValueError('integer list must be positive')
    return result


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.dense_root.exists():
        raise FileNotFoundError(args.dense_root)
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)
    if args.batch_size <= 0:
        raise ValueError('--batch-size must be positive')
    if args.max_queries_per_dataset <= 0:
        raise ValueError('--max-queries-per-dataset must be positive')
    if args.max_pairs <= 0:
        raise ValueError('--max-pairs must be positive')
    if args.max_rank <= args.top_k:
        raise ValueError('--max-rank must exceed --top-k')
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    parse_ints(args.teacher_k)
    parse_ints(args.support_k)


def positive(row: dict[str, Any]) -> bool:
    try:
        return int(row.get('label') or 0) > 0
    except (TypeError, ValueError):
        return False


def fused_rank(row: dict[str, Any]) -> int | None:
    return rank_value(row, 'fused_rank')


def rank_or_large(row: dict[str, Any]) -> int:
    return fused_rank(row) or 1_000_000_000


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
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


def selected_query_ids(
    grouped: dict[str, list[dict[str, Any]]],
    *,
    limit: int,
    mode: str,
) -> list[str]:
    query_ids = sorted(grouped)
    if len(query_ids) <= limit:
        return query_ids
    if mode == 'first':
        return query_ids[:limit]
    if limit == 1:
        return [query_ids[0]]
    step = (len(query_ids) - 1) / (limit - 1)
    selected = []
    used = set()
    for index in range(limit):
        query_id = query_ids[round(index * step)]
        if query_id in used:
            continue
        selected.append(query_id)
        used.add(query_id)
    return selected


def zscore_values(values: list[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    if std <= 0.0:
        return [0.0 for _value in values]
    return [(value - mean) / std for value in values]


def top_by_rank_field(
    rows: list[dict[str, Any]],
    *,
    field: str,
    k: int,
) -> set[str]:
    result = set()
    for row in rows:
        rank = rank_value(row, field)
        if rank is not None and rank <= k:
            result.add(str(row['doc_id']))
    return result


def top_by_score(
    rows: list[dict[str, Any]],
    *,
    field: str,
    k: int,
    outside_top_k: int | None = None,
) -> set[str]:
    candidates = []
    for row in rows:
        score = row.get(field)
        if score is None:
            continue
        rank = fused_rank(row)
        if outside_top_k is not None and rank is not None and rank <= outside_top_k:
            continue
        candidates.append(row)
    ranked = sorted(
        candidates,
        key=lambda row: (
            -float(row[field]),
            rank_or_large(row),
            str(row['doc_id']),
        ),
    )
    return {str(row['doc_id']) for row in ranked[:k]}


def load_dataset_groups(
    *,
    args: argparse.Namespace,
    dataset: str,
    gap_path: Path,
) -> dict[str, Any]:
    all_rows = [
        row
        for row in iter_jsonl(gap_path)
        if row.get('candidate_present') is not False
    ]
    grouped_all = group_rows(all_rows)
    query_ids = selected_query_ids(
        grouped_all,
        limit=args.max_queries_per_dataset,
        mode=args.query_selection,
    )
    grouped = {
        query_id: grouped_all[query_id]
        for query_id in query_ids
        if query_id in grouped_all
    }
    dense_by_query = load_dense_rankings(
        args.dense_root / dataset / 'dense_rankings.jsonl',
        top_k=args.top_k,
    )
    doc_ids = {
        str(row['doc_id'])
        for rows in grouped.values()
        for row in rows
        if rank_or_large(row) <= args.max_rank
    }
    dataset_root = args.atom_root / dataset
    query_texts = load_texts(
        dataset_root / 'queries.p1_atoms.jsonl',
        ids=set(grouped),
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
    for query_id, rows in grouped.items():
        q_tokens = query_tokens.get(query_id, set())
        for row in rows:
            doc_id = str(row['doc_id'])
            if doc_id not in doc_tokens or not q_tokens:
                row['_m626_lexical_coverage'] = 0.0
                continue
            coverage, _jaccard = lexical_score(
                doc_tokens=doc_tokens[doc_id],
                idf={token: 1.0 for token in doc_tokens[doc_id]},
                query_tokens=q_tokens,
            )
            row['_m626_lexical_coverage'] = coverage
    return {
        'dataset': dataset,
        'dense_by_query': dense_by_query,
        'doc_texts': doc_texts,
        'grouped': grouped,
        'query_texts': query_texts,
    }


def score_dataset_groups(
    datasets: dict[str, dict[str, Any]],
    *,
    args: argparse.Namespace,
    scorer: PairScorer,
) -> int:
    pairs: list[tuple[str, str]] = []
    refs: list[dict[str, Any]] = []
    dataset_cap = max(1, args.max_pairs // max(1, len(datasets)))
    for dataset in sorted(datasets):
        payload = datasets[dataset]
        query_texts = payload['query_texts']
        doc_texts = payload['doc_texts']
        dataset_pairs = 0
        for query_id, rows in sorted(payload['grouped'].items()):
            query_text = query_texts.get(query_id, '')
            if not query_text:
                continue
            for row in sorted(rows, key=lambda item: rank_or_large(item)):
                if rank_or_large(row) > args.max_rank:
                    continue
                doc_text = doc_texts.get(str(row['doc_id']), '')
                if not doc_text:
                    continue
                pairs.append((query_text, doc_text))
                refs.append(row)
                dataset_pairs += 1
                if (
                    dataset_pairs >= dataset_cap
                    or len(pairs) >= args.max_pairs
                ):
                    break
            if (
                dataset_pairs >= dataset_cap
                or len(pairs) >= args.max_pairs
            ):
                break
        if len(pairs) >= args.max_pairs:
            break
    scores = scorer.predict(pairs, batch_size=args.batch_size)
    for row, score in zip(refs, scores, strict=True):
        row['_m626_cross_score'] = float(score)
    return len(scores)


def add_cross_zscores(grouped: dict[str, list[dict[str, Any]]]) -> None:
    for rows in grouped.values():
        scored = [row for row in rows if '_m626_cross_score' in row]
        zscores = zscore_values([
            float(row['_m626_cross_score'])
            for row in scored
        ])
        for row, zscore in zip(scored, zscores, strict=True):
            row['_m626_cross_zscore'] = zscore


def top_by_lexical(
    rows: list[dict[str, Any]],
    *,
    k: int,
) -> set[str]:
    return top_by_score(rows, field='_m626_lexical_coverage', k=k)


def selected_sets_for_dataset(
    grouped: dict[str, list[dict[str, Any]]],
    *,
    teacher_k: list[int],
    support_k: list[int],
    top_k: int,
) -> dict[str, dict[str, set[str]]]:
    teachers: dict[str, dict[str, set[str]]] = defaultdict(dict)
    for query_id, rows in grouped.items():
        for k in teacher_k:
            cross_top = top_by_score(
                rows,
                field='_m626_cross_score',
                k=k,
            )
            cross_outside = top_by_score(
                rows,
                field='_m626_cross_score',
                k=k,
                outside_top_k=top_k,
            )
            teachers[f'cross_top{k}'][query_id] = cross_top
            teachers[f'cross_outside_top{k}'][query_id] = cross_outside
            for support in support_k:
                p1_top = top_by_rank_field(rows, field='p1_rank', k=support)
                bm25_top = top_by_rank_field(rows, field='bm25_rank', k=support)
                lexical_top = top_by_lexical(rows, k=support)
                teachers[
                    f'cross_top{k}_x_p1_top{support}'
                ][query_id] = cross_top & p1_top
                teachers[
                    f'cross_top{k}_x_lexcov_top{support}'
                ][query_id] = cross_top & lexical_top
                teachers[
                    f'cross_top{k}_x_p1_x_lexcov_top{support}'
                ][query_id] = cross_top & p1_top & lexical_top
                teachers[
                    f'cross_top{k}_x_bm25_top{support}'
                ][query_id] = cross_top & bm25_top
    return dict(teachers)


def evaluate_dataset(
    dataset_payload: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    grouped = dataset_payload['grouped']
    add_cross_zscores(grouped)
    teachers = selected_sets_for_dataset(
        grouped,
        teacher_k=parse_ints(args.teacher_k),
        support_k=parse_ints(args.support_k),
        top_k=args.top_k,
    )
    teacher_results = {
        name: evaluate_teacher(
            dense_by_query=dataset_payload['dense_by_query'],
            grouped=grouped,
            selected_by_query=selected_by_query,
            top_k=args.top_k,
        )
        for name, selected_by_query in sorted(teachers.items())
    }
    scored_pairs = sum(
        1
        for rows in grouped.values()
        for row in rows
        if '_m626_cross_score' in row
    )
    candidate_positive = sum(
        1
        for rows in grouped.values()
        for row in rows
        if positive(row)
    )
    return {
        'candidate_positive': candidate_positive,
        'doc_texts_loaded': len(dataset_payload['doc_texts']),
        'query_count': len(grouped),
        'query_texts_loaded': len(dataset_payload['query_texts']),
        'scored_pairs': scored_pairs,
        'teacher_results': teacher_results,
    }


def macro_teacher_summary(
    datasets: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for payload in datasets.values():
        for teacher, row in payload['teacher_results'].items():
            grouped[teacher].append(row)
    result = {}
    for teacher, rows in sorted(grouped.items()):
        result[teacher] = {}
        for key in SUMMARY_KEYS:
            values = [float(row[key]) for row in rows]
            result[teacher][key] = sum(values) / len(values) if values else 0.0
        for key in COUNT_KEYS:
            result[teacher][key] = sum(float(row[key]) for row in rows)
    return result


def best_teachers(
    summary: dict[str, dict[str, float]],
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    ranked = sorted(
        summary.items(),
        key=lambda item: (
            item[1]['selected_outside_topk_precision'],
            item[1]['under_ranked_dense_miss_coverage'],
            item[1]['selected_outside_topk_positive'],
        ),
        reverse=True,
    )
    return [
        {'name': name, 'metrics': metrics}
        for name, metrics in ranked[:limit]
    ]


def recommendation(summary: dict[str, dict[str, float]]) -> str:
    best = best_teachers(summary, limit=1)
    if not best:
        return 'reject_no_teacher'
    metrics = best[0]['metrics']
    precision = metrics['selected_outside_topk_precision']
    coverage = metrics['under_ranked_dense_miss_coverage']
    positives = metrics['selected_outside_topk_positive']
    if precision >= 0.10 and coverage >= 0.05 and positives >= 20:
        return 'continue_with_confidence_gated_teacher'
    if precision >= 0.05 and positives >= 10:
        return 'audit_more_queries_before_training'
    return 'reject_cross_teacher_for_stage1_training'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M626 / Qrels-Blind Cross-Teacher Feasibility Audit',
        '',
        'Status: diagnostic completed; no training launched.',
        '',
        f"- Recommendation: `{payload['recommendation']}`",
        f"- Scored pairs: `{payload['scored_pairs']}`",
        f"- Query selection: `{payload['config']['query_selection']}`",
        '',
        '## Best Teacher Candidates',
        '',
        (
            '| Teacher | Outside-top100 precision | Under-ranked dense-miss '
            'coverage | Selected precision | Outside positives | Selected |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for item in payload['best_teachers']:
        metrics = item['metrics']
        lines.append(
            f"| `{item['name']}` | "
            f"{metrics['selected_outside_topk_precision']:.6f} | "
            f"{metrics['under_ranked_dense_miss_coverage']:.6f} | "
            f"{metrics['selected_precision']:.6f} | "
            f"{metrics['selected_outside_topk_positive']:.0f} | "
            f"{metrics['selected']:.0f} |"
        )
    lines.extend([
        '',
        '## Dataset Coverage',
        '',
        '| Dataset | Queries | Scored pairs | Candidate positives | Query texts | Doc texts |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in sorted(payload['datasets'].items()):
        lines.append(
            f"| `{dataset}` | {row['query_count']} | "
            f"{row['scored_pairs']} | {row['candidate_positive']} | "
            f"{row['query_texts_loaded']} | {row['doc_texts_loaded']} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_with_scorer(args: argparse.Namespace, scorer: PairScorer) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm626_cross_teacher_qrels_blind_feasibility.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm626_cross_teacher_qrels_blind_feasibility.md'
    )
    raw_datasets = {}
    for path in gap_paths(args.gap_root):
        dataset = dataset_from_gap_path(path)
        if not (args.atom_root / dataset).exists():
            continue
        raw_datasets[dataset] = load_dataset_groups(
            args=args,
            dataset=dataset,
            gap_path=path,
        )
    scored_pairs = score_dataset_groups(raw_datasets, args=args, scorer=scorer)
    datasets = {
        dataset: evaluate_dataset(payload, args=args)
        for dataset, payload in sorted(raw_datasets.items())
    }
    summary = macro_teacher_summary(datasets)
    payload = {
        'best_teachers': best_teachers(summary),
        'config': {
            'atom_root': str(args.atom_root),
            'dense_root': str(args.dense_root),
            'gap_root': str(args.gap_root),
            'max_pairs': args.max_pairs,
            'max_queries_per_dataset': args.max_queries_per_dataset,
            'max_rank': args.max_rank,
            'model_name': args.model_name,
            'query_selection': args.query_selection,
            'support_k': parse_ints(args.support_k),
            'teacher_k': parse_ints(args.teacher_k),
            'top_k': args.top_k,
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'macro_teacher_summary': summary,
        'recommendation': recommendation(summary),
        'scored_pairs': scored_pairs,
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def run(args: argparse.Namespace) -> dict[str, Any]:
    scorer = CrossEncoderScorer(device=args.device, model_name=args.model_name)
    return run_with_scorer(args, scorer)


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'dataset_count': len(payload['datasets']),
        'output_root': str(args.output_root),
        'recommendation': payload['recommendation'],
        'scored_pairs': payload['scored_pairs'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
