#!/usr/bin/env python3
"""Audit P1 dense-equivalent score-surface drift.

M606 is a first-stage diagnostic.  It compares the frozen P1 native candidate
evidence exported by M604 against frozen dense rankings.  It intentionally does
not train a scorer and does not use BM25/qrels as an optimization target.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_ROOT = Path('runs/m606_p1_dense_surface_diagnostic_v1')


@dataclass(frozen=True)
class SurfaceInput:
    dataset: str
    audit_jsonl: Path
    dense_ranking_jsonl: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit P1-vs-dense first-stage score geometry.',
    )
    parser.add_argument(
        '--surface',
        action='append',
        default=[],
        metavar='DATASET=AUDIT_JSONL:DENSE_JSONL',
        help='Surface input. May be repeated.',
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--pairwise-doc-limit', type=int, default=100)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-query-jsonl', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def parse_surface_spec(spec: str) -> SurfaceInput:
    dataset, sep, paths = spec.partition('=')
    if not sep or not dataset.strip():
        raise ValueError(f'invalid --surface spec: {spec!r}')
    audit_path, sep, dense_path = paths.partition(':')
    if not sep or not audit_path or not dense_path:
        raise ValueError(f'invalid --surface paths: {spec!r}')
    return SurfaceInput(
        dataset=dataset.strip(),
        audit_jsonl=Path(audit_path),
        dense_ranking_jsonl=Path(dense_path),
    )


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def median(values: list[float]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    mid = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[mid]
    return (sorted_values[mid - 1] + sorted_values[mid]) / 2.0


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in zip(xs, ys, strict=True)
    )
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    denominator = math.sqrt(x_var * y_var)
    if denominator == 0:
        return None
    return numerator / denominator


def read_dense_rankings(
    path: Path,
    *,
    top_k: int,
) -> dict[str, list[str]]:
    rankings: dict[str, list[str]] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = str(row['query_id'])
            rankings[query_id] = [
                str(doc_id)
                for doc_id in row.get('doc_ids', [])[:top_k]
            ]
    return rankings


def read_audit_rows(path: Path) -> dict[str, list[dict[str, Any]]]:
    rows_by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows_by_query[str(row['query_id'])].append(row)
    return dict(rows_by_query)


def int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def candidate_docs(rows: list[dict[str, Any]]) -> set[str]:
    return {
        str(row['doc_id'])
        for row in rows
        if row.get('candidate_present') is not False
    }


def p1_rank_by_doc(rows: list[dict[str, Any]]) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for row in rows:
        rank = int_or_none(row.get('p1_rank'))
        if rank is not None:
            ranks[str(row['doc_id'])] = rank
    return ranks


def p1_score_by_doc(rows: list[dict[str, Any]]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for row in rows:
        score = float_or_none(row.get('p1_score'))
        if score is not None:
            scores[str(row['doc_id'])] = score
    return scores


def p1_zscore_by_doc(rows: list[dict[str, Any]]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for row in rows:
        score = float_or_none(row.get('p1_zscore'))
        if score is not None:
            scores[str(row['doc_id'])] = score
    return scores


def pairwise_dense_order_agreement(
    dense_docs: list[str],
    ranks: dict[str, int],
    *,
    limit: int,
) -> tuple[int, int]:
    present = [
        doc_id
        for doc_id in dense_docs
        if doc_id in ranks
    ][:limit]
    agreed = 0
    total = 0
    for left_index, left_doc in enumerate(present):
        left_rank = ranks[left_doc]
        for right_doc in present[left_index + 1:]:
            total += 1
            if left_rank < ranks[right_doc]:
                agreed += 1
    return agreed, total


def query_dense_surface_metrics(
    *,
    dataset: str,
    query_id: str,
    rows: list[dict[str, Any]],
    dense_docs: list[str],
    top_k: int,
    candidate_k: int,
    pairwise_doc_limit: int,
) -> dict[str, Any]:
    dense_docs = dense_docs[:top_k]
    dense_set = set(dense_docs)
    dense_rank = {
        doc_id: index + 1
        for index, doc_id in enumerate(dense_docs)
    }
    candidate_set = candidate_docs(rows)
    p1_ranks = p1_rank_by_doc(rows)
    p1_scores = p1_score_by_doc(rows)
    p1_zscores = p1_zscore_by_doc(rows)

    p1_topk = {
        doc_id
        for doc_id, rank in p1_ranks.items()
        if rank <= top_k
    }
    p1_candidates = {
        doc_id
        for doc_id, rank in p1_ranks.items()
        if rank <= candidate_k
    }
    dense_in_candidates = dense_set & candidate_set
    dense_in_p1_candidates = dense_set & p1_candidates
    dense_in_p1_topk = dense_set & p1_topk
    p1_topk_size = len(p1_topk)

    common_docs = [
        doc_id
        for doc_id in dense_docs
        if doc_id in p1_ranks
    ]
    dense_rank_values = [float(dense_rank[doc_id]) for doc_id in common_docs]
    p1_rank_values = [float(p1_ranks[doc_id]) for doc_id in common_docs]
    rank_corr = pearson(dense_rank_values, p1_rank_values)
    agreed, total_pairs = pairwise_dense_order_agreement(
        dense_docs,
        p1_ranks,
        limit=pairwise_doc_limit,
    )

    dense_zscores = [
        p1_zscores[doc_id]
        for doc_id in dense_docs
        if doc_id in p1_zscores
    ]
    top10_zscores = [
        p1_zscores[doc_id]
        for doc_id in dense_docs[:10]
        if doc_id in p1_zscores
    ]
    non_dense_topk_zscores = [
        p1_zscores[doc_id]
        for doc_id in p1_topk
        if doc_id not in dense_set and doc_id in p1_zscores
    ]
    dense_scores = [
        p1_scores[doc_id]
        for doc_id in dense_docs
        if doc_id in p1_scores
    ]
    non_dense_topk_scores = [
        p1_scores[doc_id]
        for doc_id in p1_topk
        if doc_id not in dense_set and doc_id in p1_scores
    ]

    dense_ranked_p1_ranks = [
        float(p1_ranks[doc_id])
        for doc_id in dense_docs
        if doc_id in p1_ranks
    ]
    p1_false_top_docs = [
        doc_id
        for doc_id, rank in sorted(
            p1_ranks.items(),
            key=lambda item: (item[1], item[0]),
        )
        if rank <= top_k and doc_id not in dense_set
    ][:10]
    missing_dense_docs = [
        doc_id
        for doc_id in dense_docs
        if doc_id not in p1_candidates
    ][:10]

    positive_rows = [
        row
        for row in rows
        if int_or_none(row.get('label')) == 1
        and row.get('candidate_present') is not False
    ]
    negative_rows = [
        row
        for row in rows
        if int_or_none(row.get('label')) == 0
        and row.get('candidate_present') is not False
    ]
    positive_zscores = [
        score
        for row in positive_rows
        for score in [float_or_none(row.get('p1_zscore'))]
        if score is not None
    ]
    negative_zscores = [
        score
        for row in negative_rows
        for score in [float_or_none(row.get('p1_zscore'))]
        if score is not None
    ]

    dense_count = len(dense_docs)
    return {
        'dataset': dataset,
        'query_id': query_id,
        'dense_count': dense_count,
        'audit_candidate_count': len(candidate_set),
        'p1_candidate_count': len(p1_candidates),
        'p1_topk_count': p1_topk_size,
        'dense_topk_candidate_coverage': safe_div(
            len(dense_in_candidates),
            dense_count,
        ),
        'dense_topk_p1_candidate_coverage': safe_div(
            len(dense_in_p1_candidates),
            dense_count,
        ),
        'dense_topk_p1_topk_recall': safe_div(
            len(dense_in_p1_topk),
            dense_count,
        ),
        'p1_topk_dense_precision': safe_div(
            len(dense_in_p1_topk),
            p1_topk_size,
        ),
        'p1_dense_topk_jaccard': safe_div(
            len(dense_in_p1_topk),
            len(dense_set | p1_topk),
        ),
        'dense_rank_p1_rank_pearson': rank_corr,
        'dense_pairwise_order_agreement': safe_div(agreed, total_pairs),
        'dense_pairwise_order_pairs': total_pairs,
        'dense_docs_with_p1_rank': len(common_docs),
        'dense_docs_missing_p1_candidate': dense_count - len(dense_in_p1_candidates),
        'dense_docs_missing_candidate_union': dense_count - len(dense_in_candidates),
        'mean_p1_rank_for_dense_topk': mean(dense_ranked_p1_ranks),
        'median_p1_rank_for_dense_topk': median(dense_ranked_p1_ranks),
        'mean_p1_zscore_for_dense_topk': mean(dense_zscores),
        'mean_p1_zscore_for_dense_top10': mean(top10_zscores),
        'mean_p1_zscore_for_p1_topk_not_dense': mean(non_dense_topk_zscores),
        'dense_vs_false_topk_zscore_margin': none_safe_subtract(
            mean(dense_zscores),
            mean(non_dense_topk_zscores),
        ),
        'mean_p1_score_for_dense_topk': mean(dense_scores),
        'mean_p1_score_for_p1_topk_not_dense': mean(non_dense_topk_scores),
        'dense_vs_false_topk_score_margin': none_safe_subtract(
            mean(dense_scores),
            mean(non_dense_topk_scores),
        ),
        'qrels_positive_count_in_audit_candidates': len(positive_zscores),
        'qrels_negative_count_in_audit_candidates': len(negative_zscores),
        'qrels_positive_p1_zscore_mean': mean(positive_zscores),
        'qrels_negative_p1_zscore_mean': mean(negative_zscores),
        'qrels_positive_negative_zscore_margin': none_safe_subtract(
            mean(positive_zscores),
            mean(negative_zscores),
        ),
        'examples': {
            'missing_dense_docs': missing_dense_docs,
            'p1_topk_not_dense_docs': p1_false_top_docs,
        },
    }


def none_safe_subtract(
    left: float | None,
    right: float | None,
) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def average_metric(
    rows: list[dict[str, Any]],
    key: str,
) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if row.get(key) is not None
    ]
    return mean(values)


def summarize_queries(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    metric_keys = [
        'dense_topk_candidate_coverage',
        'dense_topk_p1_candidate_coverage',
        'dense_topk_p1_topk_recall',
        'p1_topk_dense_precision',
        'p1_dense_topk_jaccard',
        'dense_rank_p1_rank_pearson',
        'dense_pairwise_order_agreement',
        'dense_docs_with_p1_rank',
        'dense_docs_missing_p1_candidate',
        'dense_docs_missing_candidate_union',
        'mean_p1_rank_for_dense_topk',
        'median_p1_rank_for_dense_topk',
        'mean_p1_zscore_for_dense_topk',
        'mean_p1_zscore_for_dense_top10',
        'mean_p1_zscore_for_p1_topk_not_dense',
        'dense_vs_false_topk_zscore_margin',
        'mean_p1_score_for_dense_topk',
        'mean_p1_score_for_p1_topk_not_dense',
        'dense_vs_false_topk_score_margin',
        'qrels_positive_negative_zscore_margin',
    ]
    summary = {
        'query_count': len(rows),
    }
    for key in metric_keys:
        summary[key] = average_metric(rows, key)
    summary['dense_pairwise_order_pairs'] = sum(
        int(row.get('dense_pairwise_order_pairs') or 0)
        for row in rows
    )
    return summary


def evaluate_surface(
    surface: SurfaceInput,
    *,
    top_k: int,
    candidate_k: int,
    pairwise_doc_limit: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dense_rankings = read_dense_rankings(
        surface.dense_ranking_jsonl,
        top_k=top_k,
    )
    audit_rows = read_audit_rows(surface.audit_jsonl)
    common_query_ids = sorted(set(dense_rankings) & set(audit_rows))
    query_rows = [
        query_dense_surface_metrics(
            dataset=surface.dataset,
            query_id=query_id,
            rows=audit_rows[query_id],
            dense_docs=dense_rankings[query_id],
            top_k=top_k,
            candidate_k=candidate_k,
            pairwise_doc_limit=pairwise_doc_limit,
        )
        for query_id in common_query_ids
    ]
    summary = summarize_queries(query_rows)
    summary.update({
        'dataset': surface.dataset,
        'audit_jsonl': str(surface.audit_jsonl),
        'dense_ranking_jsonl': str(surface.dense_ranking_jsonl),
        'dense_query_count': len(dense_rankings),
        'audit_query_count': len(audit_rows),
        'common_query_count': len(common_query_ids),
        'missing_dense_query_count': len(set(audit_rows) - set(dense_rankings)),
        'missing_audit_query_count': len(set(dense_rankings) - set(audit_rows)),
    })
    return query_rows, summary


def summarize_by_dataset(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['dataset'])].append(row)
    return {
        dataset: summarize_queries(dataset_rows)
        for dataset, dataset_rows in sorted(grouped.items())
    }


def macro_by_dataset(
    dataset_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rows = list(dataset_summaries.values())
    if not rows:
        return {'dataset_count': 0}
    metric_keys = [
        key
        for key in rows[0]
        if key != 'query_count'
        and isinstance(rows[0].get(key), (int, float))
    ]
    summary = {'dataset_count': len(rows)}
    for key in metric_keys:
        summary[key] = average_metric(rows, key)
    summary['query_count'] = sum(int(row['query_count']) for row in rows)
    return summary


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def format_float(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M606 / P1 Dense-Surface Diagnostic',
        '',
        'Status: diagnostic completed for the current bounded native surfaces.',
        '',
        'This audit compares frozen M604 P1 native candidate evidence against '
        'frozen dense top100 rankings. It is a first-stage diagnostic only: '
        'BM25 and qrels are not used as optimization objectives here.',
        '',
        '## Scope',
        '',
        f"- Top-k: `{payload['top_k']}`",
        f"- Candidate-k: `{payload['candidate_k']}`",
        f"- Pairwise doc limit/query: `{payload['pairwise_doc_limit']}`",
        '',
        'Dense ranking artifacts currently contain ordered doc ids but not '
        'raw dense scores. Therefore M606-A measures membership/order and P1 '
        'score separation, while raw dense-score calibration remains a follow-up '
        'requirement if membership/order does not explain the gap.',
        '',
        '## Dataset Matrix',
        '',
        '| Dataset | Queries | Dense in candidate | Dense in P1 cand | '
        'Dense in P1 top100 | P1 top100 precision | Rank corr | Pairwise | '
        'Mean P1 rank | Missing dense/P1 cand |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, summary in payload['dataset_summaries'].items():
        lines.append(
            '| '
            f'`{dataset}` | '
            f"{summary['query_count']} | "
            f"{format_float(summary['dense_topk_candidate_coverage'])} | "
            f"{format_float(summary['dense_topk_p1_candidate_coverage'])} | "
            f"{format_float(summary['dense_topk_p1_topk_recall'])} | "
            f"{format_float(summary['p1_topk_dense_precision'])} | "
            f"{format_float(summary['dense_rank_p1_rank_pearson'])} | "
            f"{format_float(summary['dense_pairwise_order_agreement'])} | "
            f"{format_float(summary['mean_p1_rank_for_dense_topk'])} | "
            f"{format_float(summary['dense_docs_missing_p1_candidate'])} |"
        )
    query_macro = payload['macro_by_query']
    dataset_macro = payload['macro_by_dataset']
    lines.extend([
        '',
        '## Macro',
        '',
        '| Macro | Queries | Dense in P1 cand | Dense in P1 top100 | '
        'P1 top100 precision | Rank corr | Pairwise | Mean P1 rank |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        (
            '| Query-weighted | '
            f"{query_macro['query_count']} | "
            f"{format_float(query_macro['dense_topk_p1_candidate_coverage'])} | "
            f"{format_float(query_macro['dense_topk_p1_topk_recall'])} | "
            f"{format_float(query_macro['p1_topk_dense_precision'])} | "
            f"{format_float(query_macro['dense_rank_p1_rank_pearson'])} | "
            f"{format_float(query_macro['dense_pairwise_order_agreement'])} | "
            f"{format_float(query_macro['mean_p1_rank_for_dense_topk'])} |"
        ),
        (
            '| Dataset-weighted | '
            f"{dataset_macro['query_count']} | "
            f"{format_float(dataset_macro['dense_topk_p1_candidate_coverage'])} | "
            f"{format_float(dataset_macro['dense_topk_p1_topk_recall'])} | "
            f"{format_float(dataset_macro['p1_topk_dense_precision'])} | "
            f"{format_float(dataset_macro['dense_rank_p1_rank_pearson'])} | "
            f"{format_float(dataset_macro['dense_pairwise_order_agreement'])} | "
            f"{format_float(dataset_macro['mean_p1_rank_for_dense_topk'])} |"
        ),
        '',
        '## Interpretation',
        '',
    ])
    dense_candidate = query_macro['dense_topk_p1_candidate_coverage']
    dense_top = query_macro['dense_topk_p1_topk_recall']
    rank_corr = query_macro['dense_rank_p1_rank_pearson']
    if dense_candidate is not None and dense_candidate < 0.75:
        lines.append(
            '- Dominant failure: P1 candidate membership does not cover dense '
            'top100 well enough. M607 should emphasize dense top-k membership '
            'and active-set preservation before ranking calibration.',
        )
    elif dense_top is not None and dense_top < 0.50:
        lines.append(
            '- Dominant failure: many dense-like candidates exist in the P1 '
            'candidate pool but are not ranked into P1 top100. M607 should '
            'emphasize pairwise/listwise dense order, score calibration, and '
            'active-set preservation for the missing dense tail.',
        )
    elif rank_corr is not None and rank_corr < 0.50:
        lines.append(
            '- Dominant failure: candidate membership is plausible but dense '
            'rank geometry is weak. M607 should emphasize pairwise dense order.',
        )
    else:
        lines.append(
            '- Dense membership/order are not the obvious dominant failure on '
            'this bounded surface. Next diagnostic should export raw dense '
            'scores and compare score calibration directly.',
        )
    lines.extend([
        '',
        '## Gaps In Current Artifacts',
        '',
        '- Raw dense scores are unavailable in the dense ranking JSONL, so '
        'true dense-score calibration cannot be measured yet.',
        '- Support cosine and active recall are compiler/training-surface '
        'metrics; they are not present in M604 native candidate JSONL.',
        '- Qrels positive/negative margins are emitted as context only and '
        'must not be used as first-stage M607 objectives.',
        '',
        '## Artifacts',
        '',
        f"- JSON: `{payload['output_json']}`",
        f"- Query JSONL: `{payload['output_query_jsonl']}`",
        '',
    ])
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    if not args.surface:
        raise SystemExit('at least one --surface is required')
    surfaces = [parse_surface_spec(spec) for spec in args.surface]
    output_root = args.output_root
    output_json = args.output_json or output_root / (
        'm606_p1_dense_surface_diagnostic.json'
    )
    output_query_jsonl = args.output_query_jsonl or output_root / (
        'm606_p1_dense_surface_queries.jsonl'
    )
    output_md = args.output_md or output_root / (
        'm606_p1_dense_surface_diagnostic.md'
    )

    all_query_rows: list[dict[str, Any]] = []
    input_summaries: list[dict[str, Any]] = []
    for surface in surfaces:
        query_rows, input_summary = evaluate_surface(
            surface,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            pairwise_doc_limit=args.pairwise_doc_limit,
        )
        all_query_rows.extend(query_rows)
        input_summaries.append(input_summary)

    dataset_summaries = summarize_by_dataset(all_query_rows)
    payload = {
        'top_k': args.top_k,
        'candidate_k': args.candidate_k,
        'pairwise_doc_limit': args.pairwise_doc_limit,
        'input_summaries': input_summaries,
        'dataset_summaries': dataset_summaries,
        'macro_by_query': summarize_queries(all_query_rows),
        'macro_by_dataset': macro_by_dataset(dataset_summaries),
        'query_examples': sorted(
            all_query_rows,
            key=lambda row: (
                row['dense_topk_p1_topk_recall'],
                row['dense_topk_p1_candidate_coverage'],
                row['query_id'],
            ),
        )[:25],
        'output_json': str(output_json),
        'output_query_jsonl': str(output_query_jsonl),
    }
    write_json(output_json, payload)
    write_jsonl(output_query_jsonl, all_query_rows)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(f'wrote {output_json}')
    print(f'wrote {output_query_jsonl}')
    print(f'wrote {output_md}')


if __name__ == '__main__':
    main()
