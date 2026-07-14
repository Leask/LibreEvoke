#!/usr/bin/env python3
"""Estimate dense-score boundary-oracle headroom for M653.

This diagnostic uses top256 dense rankings with raw scores to ask whether the
P1.3 top100 gap is theoretically recoverable by score/rank calibration inside
the existing P1 candidate surface.  It does not train or tune a model.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_DENSE_ROOT = Path('runs/m653_dense_teacher_top256_canary_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m653_dense_boundary_oracle_canary_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit dense-score boundary oracle over P1 candidates.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-query-jsonl', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=256)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.dense_root.exists():
        raise FileNotFoundError(args.dense_root)
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.candidate_k < args.top_k:
        raise ValueError('--candidate-k must be >= --top-k')


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            yield row


def int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0.0:
        return None
    return numerator / denominator


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def dataset_from_gap_path(path: Path) -> str:
    suffix = '_m604_p1_scorer_gap.jsonl'
    if path.name.endswith(suffix):
        return path.name[:-len(suffix)]
    return path.stem


def load_gap_rows(
    gap_root: Path,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for path in sorted(gap_root.glob('*_m604_p1_scorer_gap.jsonl')):
        dataset = dataset_from_gap_path(path)
        for row in iter_jsonl(path):
            rows[dataset][str(row['query_id'])].append(row)
    return {
        dataset: dict(query_rows)
        for dataset, query_rows in rows.items()
    }


def load_dense_rankings(
    dense_root: Path,
) -> dict[str, dict[str, dict[str, Any]]]:
    rankings: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in sorted(dense_root.glob('*/dense_rankings.jsonl')):
        dataset = path.parent.name
        for row in iter_jsonl(path):
            doc_ids = row.get('doc_ids')
            scores = row.get('scores')
            if not isinstance(doc_ids, list):
                raise ValueError(f'{path}: doc_ids must be a list')
            if not isinstance(scores, list):
                raise ValueError(f'{path}: scores must be present for oracle')
            if len(doc_ids) != len(scores):
                raise ValueError(f'{path}: doc_ids/scores length mismatch')
            rankings[dataset][str(row['query_id'])] = {
                'doc_ids': [str(doc_id) for doc_id in doc_ids],
                'scores': [float(score) for score in scores],
            }
    return dict(rankings)


def p1_maps(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, float], dict[str, float]]:
    ranks: dict[str, int] = {}
    scores: dict[str, float] = {}
    zscores: dict[str, float] = {}
    for row in rows:
        doc_id = str(row.get('doc_id'))
        rank = int_or_none(row.get('p1_rank'))
        score = float_or_none(row.get('p1_score'))
        zscore = float_or_none(row.get('p1_zscore'))
        if rank is not None:
            ranks[doc_id] = rank
        if score is not None:
            scores[doc_id] = score
        if zscore is not None:
            zscores[doc_id] = zscore
    return ranks, scores, zscores


def top_docs_by_rank(ranks: dict[str, int], *, top_k: int) -> set[str]:
    return {
        doc_id
        for doc_id, rank in ranks.items()
        if rank <= top_k
    }


def dense_score_map(dense_row: dict[str, Any]) -> dict[str, float]:
    return {
        doc_id: score
        for doc_id, score in zip(
            dense_row['doc_ids'],
            dense_row['scores'],
            strict=True,
        )
    }


def query_oracle_metrics(
    *,
    dataset: str,
    query_id: str,
    rows: list[dict[str, Any]],
    dense_row: dict[str, Any],
    top_k: int,
    candidate_k: int,
) -> dict[str, Any]:
    p1_ranks, p1_scores, p1_zscores = p1_maps(rows)
    dense_docs = list(dense_row['doc_ids'])
    dense_scores = dense_score_map(dense_row)
    dense_top = set(dense_docs[:top_k])
    p1_top = top_docs_by_rank(p1_ranks, top_k=top_k)
    p1_candidate = top_docs_by_rank(p1_ranks, top_k=candidate_k)

    baseline_overlap = safe_div(len(dense_top & p1_top), top_k)
    dense_top_in_candidate = dense_top & p1_candidate
    false_p1_top = p1_top - dense_top
    missing_dense_top = dense_top - p1_top

    oracle_candidates = [
        doc_id
        for doc_id in p1_candidate
        if doc_id in dense_scores
    ]
    oracle_top = set(
        sorted(
            oracle_candidates,
            key=lambda doc_id: (-dense_scores[doc_id], doc_id),
        )[:top_k],
    )
    oracle_overlap = safe_div(len(dense_top & oracle_top), top_k)

    boundary_dense_scores = [
        dense_scores[doc_id]
        for doc_id in missing_dense_top
        if doc_id in dense_scores
    ]
    false_dense_scores = [
        dense_scores[doc_id]
        for doc_id in false_p1_top
        if doc_id in dense_scores
    ]
    boundary_p1_scores = [
        p1_scores[doc_id]
        for doc_id in missing_dense_top
        if doc_id in p1_scores
    ]
    false_p1_scores = [
        p1_scores[doc_id]
        for doc_id in false_p1_top
        if doc_id in p1_scores
    ]
    boundary_p1_zscores = [
        p1_zscores[doc_id]
        for doc_id in missing_dense_top
        if doc_id in p1_zscores
    ]
    false_p1_zscores = [
        p1_zscores[doc_id]
        for doc_id in false_p1_top
        if doc_id in p1_zscores
    ]

    pair_dense_margins = []
    pair_p1_margin_errors = []
    for dense_doc in missing_dense_top:
        if dense_doc not in dense_scores or dense_doc not in p1_scores:
            continue
        for false_doc in false_p1_top:
            if false_doc not in dense_scores or false_doc not in p1_scores:
                continue
            pair_dense_margins.append(
                dense_scores[dense_doc] - dense_scores[false_doc],
            )
            pair_p1_margin_errors.append(
                p1_scores[false_doc] - p1_scores[dense_doc],
            )

    return {
        'dataset': dataset,
        'query_id': query_id,
        'baseline_dense_top100_overlap': baseline_overlap,
        'oracle_dense_top100_overlap': oracle_overlap,
        'oracle_overlap_gain': None
        if baseline_overlap is None or oracle_overlap is None
        else oracle_overlap - baseline_overlap,
        'dense_top100_in_p1_candidate_rate': safe_div(
            len(dense_top_in_candidate),
            top_k,
        ),
        'missing_dense_top100_count': len(missing_dense_top),
        'false_p1_top100_count': len(false_p1_top),
        'oracle_candidate_count_with_dense_score': len(oracle_candidates),
        'missing_dense_top100_mean_dense_score': mean(boundary_dense_scores),
        'false_p1_top100_mean_dense_score': mean(false_dense_scores),
        'dense_boundary_vs_false_dense_margin': None
        if not boundary_dense_scores or not false_dense_scores
        else mean(boundary_dense_scores) - mean(false_dense_scores),
        'missing_dense_top100_mean_p1_score': mean(boundary_p1_scores),
        'false_p1_top100_mean_p1_score': mean(false_p1_scores),
        'p1_false_vs_missing_score_margin': None
        if not boundary_p1_scores or not false_p1_scores
        else mean(false_p1_scores) - mean(boundary_p1_scores),
        'missing_dense_top100_mean_p1_zscore': mean(boundary_p1_zscores),
        'false_p1_top100_mean_p1_zscore': mean(false_p1_zscores),
        'p1_false_vs_missing_zscore_margin': None
        if not boundary_p1_zscores or not false_p1_zscores
        else mean(false_p1_zscores) - mean(boundary_p1_zscores),
        'pairwise_dense_margin_mean': mean(pair_dense_margins),
        'pairwise_p1_margin_error_mean': mean(pair_p1_margin_errors),
        'pair_count': len(pair_dense_margins),
    }


def average(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if isinstance(row.get(key), (int, float)) and row.get(key) is not None
    ]
    return mean(values)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        'baseline_dense_top100_overlap',
        'oracle_dense_top100_overlap',
        'oracle_overlap_gain',
        'dense_top100_in_p1_candidate_rate',
        'missing_dense_top100_count',
        'false_p1_top100_count',
        'oracle_candidate_count_with_dense_score',
        'dense_boundary_vs_false_dense_margin',
        'p1_false_vs_missing_score_margin',
        'p1_false_vs_missing_zscore_margin',
        'pairwise_dense_margin_mean',
        'pairwise_p1_margin_error_mean',
        'pair_count',
    ]
    summary: dict[str, Any] = {'query_count': len(rows)}
    for key in keys:
        summary[key] = average(rows, key)
    return summary


def dataset_macro(dataset_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = list(dataset_summaries.values())
    if not rows:
        return {'dataset_count': 0}
    keys = sorted({key for row in rows for key in row})
    output: dict[str, Any] = {'dataset_count': len(rows)}
    for key in keys:
        values = [
            float(row[key])
            for row in rows
            if isinstance(row.get(key), (int, float)) and row.get(key) is not None
        ]
        if values:
            output[key] = sum(values) / len(values)
    output['query_count'] = sum(int(row.get('query_count') or 0) for row in rows)
    return output


def analyze(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dense_rankings = load_dense_rankings(args.dense_root)
    gap_rows = load_gap_rows(args.gap_root)
    query_rows = []
    input_summaries = []
    for dataset in sorted(set(dense_rankings) & set(gap_rows)):
        common_query_ids = sorted(
            set(dense_rankings[dataset]) & set(gap_rows[dataset]),
        )
        input_summaries.append({
            'dataset': dataset,
            'dense_query_count': len(dense_rankings[dataset]),
            'gap_query_count': len(gap_rows[dataset]),
            'common_query_count': len(common_query_ids),
        })
        for query_id in common_query_ids:
            query_rows.append(
                query_oracle_metrics(
                    dataset=dataset,
                    query_id=query_id,
                    rows=gap_rows[dataset][query_id],
                    dense_row=dense_rankings[dataset][query_id],
                    top_k=args.top_k,
                    candidate_k=args.candidate_k,
                ),
            )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in query_rows:
        grouped[str(row['dataset'])].append(row)
    dataset_summaries = {
        dataset: summarize(rows)
        for dataset, rows in sorted(grouped.items())
    }
    payload = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'scope': {
            'gap_root': str(args.gap_root),
            'dense_root': str(args.dense_root),
            'top_k': args.top_k,
            'candidate_k': args.candidate_k,
        },
        'input_summaries': input_summaries,
        'dataset_summaries': dataset_summaries,
        'macro_by_query': summarize(query_rows),
        'macro_by_dataset': dataset_macro(dataset_summaries),
        'worst_queries': sorted(
            query_rows,
            key=lambda row: (
                row.get('oracle_overlap_gain') or 0.0,
                -(row.get('missing_dense_top100_count') or 0.0),
                row['dataset'],
                row['query_id'],
            ),
        )[:30],
    }
    return payload, query_rows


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


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_markdown(payload: dict[str, Any], output_json: Path) -> str:
    lines = [
        '# M653-C Dense Boundary Oracle',
        '',
        'Status: diagnostic completed; no model promoted.',
        '',
        'This oracle checks whether the P1.3 top100 dense-equivalence gap is '
        'recoverable inside the existing P1 top256 candidate surface when raw '
        'dense scores are available.  It is a teacher-headroom measurement, '
        'not a train/eval result.',
        '',
        '## Scope',
        '',
        f"- Gap root: `{payload['scope']['gap_root']}`",
        f"- Dense root: `{payload['scope']['dense_root']}`",
        f"- Top-k: `{payload['scope']['top_k']}`",
        f"- Candidate-k: `{payload['scope']['candidate_k']}`",
        '',
        '## Dataset Matrix',
        '',
        '| Dataset | Q | Baseline O@100 | Oracle O@100 | Gain | '
        'Dense in cand | Missing dense | Raw margin | P1 wrong margin |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['dataset_summaries'].items():
        lines.append(
            f"| `{dataset}` | {fmt(row.get('query_count'))} | "
            f"{fmt(row.get('baseline_dense_top100_overlap'))} | "
            f"{fmt(row.get('oracle_dense_top100_overlap'))} | "
            f"{fmt(row.get('oracle_overlap_gain'))} | "
            f"{fmt(row.get('dense_top100_in_p1_candidate_rate'))} | "
            f"{fmt(row.get('missing_dense_top100_count'))} | "
            f"{fmt(row.get('dense_boundary_vs_false_dense_margin'))} | "
            f"{fmt(row.get('p1_false_vs_missing_score_margin'))} |"
        )
    lines.extend([
        '',
        '## Macro',
        '',
        '| Macro | Q | Baseline O@100 | Oracle O@100 | Gain | '
        'Dense in cand | Missing dense | Raw margin | P1 wrong margin |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        macro_row('Query-weighted', payload['macro_by_query']),
        macro_row('Dataset-weighted', payload['macro_by_dataset']),
        '',
        '## Interpretation',
        '',
    ])
    gain = payload['macro_by_query'].get('oracle_overlap_gain')
    raw_margin = payload['macro_by_query'].get('dense_boundary_vs_false_dense_margin')
    p1_error = payload['macro_by_query'].get('p1_false_vs_missing_score_margin')
    if gain is not None and gain > 0.03:
        lines.append(
            '- The dense-score oracle has enough headroom to justify a '
            'boundary-calibration compiler objective.',
        )
    else:
        lines.append(
            '- The oracle headroom is small; do not scale training until the '
            'teacher surface is checked on a broader artifact.',
        )
    if raw_margin is not None and raw_margin > 0.0:
        lines.append(
            '- Raw dense scores separate missing dense top100 docs from false '
            'P1 top100 docs, so the teacher contains a usable ordering signal.',
        )
    if p1_error is not None and p1_error > 0.0:
        lines.append(
            '- P1 scores rank false top100 documents above missing dense '
            'top100 documents on average.  This is the direct error the next '
            'first-stage loss must correct.',
        )
    lines.extend([
        '',
        '## Next Step',
        '',
        '- Build M653-D boundary-calibration training rows from this oracle.',
        '- Train only query-side/output compiler changes.',
        '- Gate on O@100/O@256, support cosine, active support, and CUB before '
        'considering retrieval metrics.',
        '',
        '## Artifacts',
        '',
        f"- JSON: `{output_json}`",
        f"- Query JSONL: `{payload['output_query_jsonl']}`",
        '',
    ])
    return '\n'.join(lines) + '\n'


def macro_row(label: str, row: dict[str, Any]) -> str:
    return (
        f"| {label} | {fmt(row.get('query_count'))} | "
        f"{fmt(row.get('baseline_dense_top100_overlap'))} | "
        f"{fmt(row.get('oracle_dense_top100_overlap'))} | "
        f"{fmt(row.get('oracle_overlap_gain'))} | "
        f"{fmt(row.get('dense_top100_in_p1_candidate_rate'))} | "
        f"{fmt(row.get('missing_dense_top100_count'))} | "
        f"{fmt(row.get('dense_boundary_vs_false_dense_margin'))} | "
        f"{fmt(row.get('p1_false_vs_missing_score_margin'))} |"
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_root = args.output_root
    output_json = args.output_json or output_root / 'm653_dense_boundary_oracle.json'
    output_query_jsonl = args.output_query_jsonl or (
        output_root / 'm653_dense_boundary_oracle_query_rows.jsonl'
    )
    output_md = args.output_md or Path(
        'docs/research-reports/m0600-m0699/ii42-m653-dense-boundary-oracle-report.md',
    )
    payload, query_rows = analyze(args)
    payload['output_query_jsonl'] = str(output_query_jsonl)
    write_json(output_json, payload)
    write_jsonl(output_query_jsonl, query_rows)
    output_md.write_text(
        render_markdown(payload, output_json),
        encoding='utf-8',
    )
    print(f'[m653-oracle] wrote {output_json}')
    print(f'[m653-oracle] wrote {output_query_jsonl}')
    print(f'[m653-oracle] wrote {output_md}')


if __name__ == '__main__':
    main()
