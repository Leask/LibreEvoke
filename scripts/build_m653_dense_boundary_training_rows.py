#!/usr/bin/env python3
"""Build M653 dense-boundary pairwise training rows.

The output rows are first-stage teacher constraints only:

- positive side: dense top100 doc currently missing from P1 top100;
- negative side: false P1 top100 doc not in dense top100;
- target signal: raw dense score/rank margin;
- diagnostic signal: current P1 score/z-score margin.

No qrels, BM25, reranker, or dataset-specific tuning is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_DENSE_ROOT = Path('runs/m653_dense_teacher_top256_canary_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m653_dense_boundary_training_rows_canary_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build dense-boundary pairwise teacher rows for M653.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--dense-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-jsonl', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=256)
    parser.add_argument('--max-pairs-per-query', type=int, default=64)
    parser.add_argument('--dev-ratio', type=float, default=0.20)
    parser.add_argument('--test-ratio', type=float, default=0.20)
    parser.add_argument('--split-salt', default='m653-dense-boundary-v1')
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
    if args.max_pairs_per_query <= 0:
        raise ValueError('--max-pairs-per-query must be positive')
    if not 0.0 <= args.dev_ratio < 1.0:
        raise ValueError('--dev-ratio must be in [0, 1)')
    if not 0.0 <= args.test_ratio < 1.0:
        raise ValueError('--test-ratio must be in [0, 1)')
    if args.dev_ratio + args.test_ratio >= 1.0:
        raise ValueError('dev/test split ratios must leave train rows')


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
                raise ValueError(f'{path}: scores must be present')
            if len(doc_ids) != len(scores):
                raise ValueError(f'{path}: doc_ids/scores length mismatch')
            rankings[dataset][str(row['query_id'])] = {
                'doc_ids': [str(doc_id) for doc_id in doc_ids],
                'scores': [float(score) for score in scores],
            }
    return dict(rankings)


def p1_maps(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    output: dict[str, dict[str, float | int]] = {}
    for row in rows:
        doc_id = str(row.get('doc_id'))
        rank = int_or_none(row.get('p1_rank'))
        if rank is None:
            continue
        output[doc_id] = {
            'p1_rank': rank,
            'p1_score': float_or_none(row.get('p1_score')),
            'p1_zscore': float_or_none(row.get('p1_zscore')),
        }
    return output


def split_for_query(dataset: str, query_id: str, *, salt: str, dev_ratio: float,
                    test_ratio: float) -> str:
    digest = hashlib.sha256(
        f'{salt}\t{dataset}\t{query_id}'.encode('utf-8'),
    ).digest()
    value = int.from_bytes(digest[:8], byteorder='big') / float(2 ** 64)
    if value < test_ratio:
        return 'test'
    if value < test_ratio + dev_ratio:
        return 'dev'
    return 'train'


def pair_sort_key(row: dict[str, Any]) -> tuple[float, float, str, str]:
    dense_margin = float(row['target_dense_margin'])
    p1_error = float(row['current_p1_margin_error'])
    return (-dense_margin, -p1_error, row['positive_doc_id'], row['negative_doc_id'])


def query_rows(
    *,
    args: argparse.Namespace,
    dataset: str,
    query_id: str,
    gap_rows: list[dict[str, Any]],
    dense_row: dict[str, Any],
) -> list[dict[str, Any]]:
    dense_doc_ids = list(dense_row['doc_ids'])
    dense_scores = {
        doc_id: float(score)
        for doc_id, score in zip(dense_row['doc_ids'], dense_row['scores'], strict=True)
    }
    dense_rank = {
        doc_id: rank
        for rank, doc_id in enumerate(dense_doc_ids, start=1)
    }
    dense_top = set(dense_doc_ids[:args.top_k])
    p1 = p1_maps(gap_rows)
    p1_top = {
        doc_id
        for doc_id, data in p1.items()
        if int(data['p1_rank']) <= args.top_k
    }
    p1_candidate = {
        doc_id
        for doc_id, data in p1.items()
        if int(data['p1_rank']) <= args.candidate_k
    }
    positives = sorted(
        dense_top - p1_top,
        key=lambda doc_id: (dense_rank.get(doc_id, 10**9), doc_id),
    )
    negatives = sorted(
        (p1_top - dense_top) & set(dense_scores),
        key=lambda doc_id: (int(p1[doc_id]['p1_rank']), doc_id),
    )
    split = split_for_query(
        dataset,
        query_id,
        salt=args.split_salt,
        dev_ratio=args.dev_ratio,
        test_ratio=args.test_ratio,
    )
    rows = []
    for positive_doc_id in positives:
        if positive_doc_id not in p1_candidate:
            continue
        positive_p1 = p1.get(positive_doc_id)
        if positive_p1 is None:
            continue
        for negative_doc_id in negatives:
            negative_p1 = p1.get(negative_doc_id)
            if negative_p1 is None:
                continue
            dense_margin = (
                dense_scores[positive_doc_id] - dense_scores[negative_doc_id]
            )
            p1_score_pos = positive_p1.get('p1_score')
            p1_score_neg = negative_p1.get('p1_score')
            p1_z_pos = positive_p1.get('p1_zscore')
            p1_z_neg = negative_p1.get('p1_zscore')
            p1_margin = None
            p1_error = None
            if p1_score_pos is not None and p1_score_neg is not None:
                p1_margin = float(p1_score_pos) - float(p1_score_neg)
                p1_error = -p1_margin
            p1_z_margin = None
            p1_z_error = None
            if p1_z_pos is not None and p1_z_neg is not None:
                p1_z_margin = float(p1_z_pos) - float(p1_z_neg)
                p1_z_error = -p1_z_margin
            rows.append({
                'dataset': dataset,
                'query_id': query_id,
                'split': split,
                'positive_doc_id': positive_doc_id,
                'negative_doc_id': negative_doc_id,
                'positive_dense_rank': dense_rank[positive_doc_id],
                'negative_p1_rank': int(negative_p1['p1_rank']),
                'positive_p1_rank': int(positive_p1['p1_rank']),
                'positive_dense_score': dense_scores[positive_doc_id],
                'negative_dense_score': dense_scores[negative_doc_id],
                'target_dense_margin': dense_margin,
                'current_p1_margin': p1_margin,
                'current_p1_margin_error': p1_error,
                'current_p1_zmargin': p1_z_margin,
                'current_p1_zmargin_error': p1_z_error,
                'target_direction': 'positive_doc_should_rank_above_negative_doc',
                'qrels_used': False,
                'bm25_used': False,
            })
    return sorted(rows, key=pair_sort_key)[:args.max_pairs_per_query]


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    dense_rankings = load_dense_rankings(args.dense_root)
    gap_rows = load_gap_rows(args.gap_root)
    rows = []
    for dataset in sorted(set(dense_rankings) & set(gap_rows)):
        for query_id in sorted(set(dense_rankings[dataset]) & set(gap_rows[dataset])):
            rows.extend(
                query_rows(
                    args=args,
                    dataset=dataset,
                    query_id=query_id,
                    gap_rows=gap_rows[dataset][query_id],
                    dense_row=dense_rankings[dataset][query_id],
                ),
            )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        'target_dense_margin',
        'current_p1_margin',
        'current_p1_margin_error',
        'current_p1_zmargin',
        'current_p1_zmargin_error',
        'positive_dense_rank',
        'positive_p1_rank',
        'negative_p1_rank',
    ]
    summary: dict[str, Any] = {
        'pair_count': len(rows),
        'query_count': len({(row['dataset'], row['query_id']) for row in rows}),
    }
    for key in keys:
        values = [
            float(row[key])
            for row in rows
            if isinstance(row.get(key), (int, float)) and row.get(key) is not None
        ]
        summary[f'mean_{key}'] = mean(values)
    return summary


def grouped_summary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    return {
        group: summarize(group_rows)
        for group, group_rows in sorted(grouped.items())
    }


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


def render_markdown(payload: dict[str, Any], output_jsonl: Path) -> str:
    lines = [
        '# M653-D Dense Boundary Training Rows',
        '',
        'Status: training rows built; no model promoted.',
        '',
        'Rows encode dense-only pairwise boundary constraints.  Qrels, BM25, '
        'rerankers, and learned gates are not used.',
        '',
        '## Scope',
        '',
        f"- Gap root: `{payload['scope']['gap_root']}`",
        f"- Dense root: `{payload['scope']['dense_root']}`",
        f"- Top-k: `{payload['scope']['top_k']}`",
        f"- Candidate-k: `{payload['scope']['candidate_k']}`",
        f"- Max pairs/query: `{payload['scope']['max_pairs_per_query']}`",
        '',
        '## Macro',
        '',
        '| Scope | Pairs | Queries | Dense margin | P1 margin | P1 error | '
        'Z error | Pos dense rank | Pos P1 rank | Neg P1 rank |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        summary_row('All', payload['macro']),
    ]
    for split, row in payload['split_summaries'].items():
        lines.append(summary_row(f'Split `{split}`', row))
    lines.extend([
        '',
        '## Dataset Matrix',
        '',
        '| Dataset | Pairs | Queries | Dense margin | P1 error | Z error |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in payload['dataset_summaries'].items():
        lines.append(
            f"| `{dataset}` | {fmt(row.get('pair_count'))} | "
            f"{fmt(row.get('query_count'))} | "
            f"{fmt(row.get('mean_target_dense_margin'))} | "
            f"{fmt(row.get('mean_current_p1_margin_error'))} | "
            f"{fmt(row.get('mean_current_p1_zmargin_error'))} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- The row set is suitable for a first-stage boundary-calibration '
        'compiler canary if train/dev/test all contain pairs.',
        '- The target margin is small, so the compiler should use low residual '
        'scale and strict overlap/support gates.',
        '- This row set does not justify BM25/reranker work; it only proves '
        'that dense teacher boundary constraints can be materialized.',
        '',
        '## Artifacts',
        '',
        f"- JSON: `{payload['output_json']}`",
        f"- JSONL: `{output_jsonl}`",
        '',
    ])
    return '\n'.join(lines) + '\n'


def summary_row(label: str, row: dict[str, Any]) -> str:
    return (
        f"| {label} | {fmt(row.get('pair_count'))} | "
        f"{fmt(row.get('query_count'))} | "
        f"{fmt(row.get('mean_target_dense_margin'))} | "
        f"{fmt(row.get('mean_current_p1_margin'))} | "
        f"{fmt(row.get('mean_current_p1_margin_error'))} | "
        f"{fmt(row.get('mean_current_p1_zmargin_error'))} | "
        f"{fmt(row.get('mean_positive_dense_rank'))} | "
        f"{fmt(row.get('mean_positive_p1_rank'))} | "
        f"{fmt(row.get('mean_negative_p1_rank'))} |"
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_root = args.output_root
    output_jsonl = args.output_jsonl or (
        output_root / 'm653_dense_boundary_training_rows.jsonl'
    )
    output_json = args.output_json or (
        output_root / 'm653_dense_boundary_training_rows_summary.json'
    )
    output_md = args.output_md or Path(
        'docs/research-reports/m0600-m0699/ii42-m653-dense-boundary-training-rows-report.md',
    )
    rows = build_rows(args)
    payload = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'scope': {
            'gap_root': str(args.gap_root),
            'dense_root': str(args.dense_root),
            'top_k': args.top_k,
            'candidate_k': args.candidate_k,
            'max_pairs_per_query': args.max_pairs_per_query,
            'dev_ratio': args.dev_ratio,
            'test_ratio': args.test_ratio,
            'split_salt': args.split_salt,
        },
        'macro': summarize(rows),
        'dataset_summaries': grouped_summary(rows, 'dataset'),
        'split_summaries': grouped_summary(rows, 'split'),
        'output_json': str(output_json),
        'output_jsonl': str(output_jsonl),
    }
    write_json(output_json, payload)
    write_jsonl(output_jsonl, rows)
    output_md.write_text(render_markdown(payload, output_jsonl), encoding='utf-8')
    print(f'[m653-rows] wrote {output_json}')
    print(f'[m653-rows] wrote {output_jsonl}')
    print(f'[m653-rows] wrote {output_md}')


if __name__ == '__main__':
    main()
