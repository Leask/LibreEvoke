#!/usr/bin/env python3
"""Audit whether M604 under-ranked positives are globally separable.

M611 is a diagnostic between the P1.3 first-stage surface and any future
second-stage scorer.  It compares candidate-present positives outside top100
against non-relevant documents near the top100 boundary.  If these groups are
not separable by native global features, a larger reranker search is unlikely
to be a useful next step.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


FEATURES = (
    'fused_score',
    'fused_zscore',
    'p1_score',
    'p1_zscore',
    'p1_rr',
    'bm25_score',
    'bm25_zscore',
    'bm25_rr',
    'source_count',
    'rrf_p1_bm25_fused_k100',
    'rrf_p1_bm25_k100',
)

DEFAULT_OUTPUT_ROOT = Path('runs/m611_p1p3_score_separability_v1')


@dataclass(frozen=True)
class ExampleSet:
    bottom_negatives: list[dict[str, Any]]
    under_ranked_positives: list[dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M611 score separability from M604 JSONL rows.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--bottom-start-rank', type=int, default=80)
    parser.add_argument('--oracle-preserve-top-k', default='95,98,99')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.bottom_start_rank <= 0:
        raise ValueError('--bottom-start-rank must be positive')
    if args.bottom_start_rank > args.top_k:
        raise ValueError('--bottom-start-rank must be <= --top-k')
    for path in args.input_jsonl:
        if not path.exists():
            raise FileNotFoundError(path)


def parse_int_csv(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not values:
        raise ValueError('expected at least one integer')
    return values


def iter_jsonl(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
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
                    raise ValueError(f'{path}:{line_no}: expected object row')
                yield row


def load_rows(paths: Iterable[Path]) -> list[dict[str, Any]]:
    return list(iter_jsonl(paths))


def rank_value(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def numeric(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def reciprocal_rank(rank: int | None, *, k: float) -> float:
    if rank is None:
        return 0.0
    return 1.0 / (k + float(rank))


def feature_value(row: dict[str, Any], feature: str) -> float | None:
    if feature == 'rrf_p1_bm25_fused_k100':
        return (
            reciprocal_rank(rank_value(row, 'p1_rank'), k=100.0)
            + reciprocal_rank(rank_value(row, 'bm25_rank'), k=100.0)
            + reciprocal_rank(rank_value(row, 'fused_rank'), k=100.0)
        )
    if feature == 'rrf_p1_bm25_k100':
        return (
            reciprocal_rank(rank_value(row, 'p1_rank'), k=100.0)
            + reciprocal_rank(rank_value(row, 'bm25_rank'), k=100.0)
        )
    return numeric(row, feature)


def is_under_ranked_positive(row: dict[str, Any], *, top_k: int) -> bool:
    if row.get('candidate_present') is False:
        return False
    if row.get('label') != 1:
        return False
    fused_rank = rank_value(row, 'fused_rank')
    return fused_rank is None or fused_rank > top_k


def is_bottom_topk_negative(
    row: dict[str, Any],
    *,
    bottom_start_rank: int,
    top_k: int,
) -> bool:
    if row.get('candidate_present') is False:
        return False
    if row.get('label') == 1:
        return False
    fused_rank = rank_value(row, 'fused_rank')
    return (
        fused_rank is not None
        and bottom_start_rank <= fused_rank <= top_k
    )


def query_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['dataset']), str(row['query_id'])


def group_examples(
    rows: list[dict[str, Any]],
    *,
    bottom_start_rank: int,
    top_k: int,
) -> dict[tuple[str, str], ExampleSet]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[query_key(row)].append(row)
    examples = {}
    for key, query_rows in grouped.items():
        positives = [
            row
            for row in query_rows
            if is_under_ranked_positive(row, top_k=top_k)
        ]
        negatives = [
            row
            for row in query_rows
            if is_bottom_topk_negative(
                row,
                bottom_start_rank=bottom_start_rank,
                top_k=top_k,
            )
        ]
        if positives or negatives:
            examples[key] = ExampleSet(
                bottom_negatives=negatives,
                under_ranked_positives=positives,
            )
    return examples


def auc_from_values(
    positives: list[float],
    negatives: list[float],
) -> float | None:
    if not positives or not negatives:
        return None
    wins = 0.0
    total = 0
    for positive in positives:
        for negative in negatives:
            total += 1
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / total if total else None


def summarize_feature_global(
    rows: list[dict[str, Any]],
    *,
    feature: str,
    bottom_start_rank: int,
    top_k: int,
) -> dict[str, Any]:
    positives = [
        value
        for row in rows
        if is_under_ranked_positive(row, top_k=top_k)
        for value in [feature_value(row, feature)]
        if value is not None
    ]
    negatives = [
        value
        for row in rows
        if is_bottom_topk_negative(
            row,
            bottom_start_rank=bottom_start_rank,
            top_k=top_k,
        )
        for value in [feature_value(row, feature)]
        if value is not None
    ]
    auc = auc_from_values(positives, negatives)
    return {
        'auc': auc,
        'negative_count': len(negatives),
        'negative_mean': mean(negatives),
        'positive_count': len(positives),
        'positive_mean': mean(positives),
    }


def summarize_feature_query_pairwise(
    examples: dict[tuple[str, str], ExampleSet],
    *,
    feature: str,
) -> dict[str, Any]:
    wins = 0.0
    total = 0
    query_aucs = []
    dataset_wins: dict[str, float] = defaultdict(float)
    dataset_totals: dict[str, int] = defaultdict(int)
    for (dataset, _query_id), example_set in examples.items():
        positives = [
            value
            for row in example_set.under_ranked_positives
            for value in [feature_value(row, feature)]
            if value is not None
        ]
        negatives = [
            value
            for row in example_set.bottom_negatives
            for value in [feature_value(row, feature)]
            if value is not None
        ]
        query_auc = auc_from_values(positives, negatives)
        if query_auc is None:
            continue
        query_aucs.append(query_auc)
        pair_count = len(positives) * len(negatives)
        wins += query_auc * pair_count
        total += pair_count
        dataset_wins[dataset] += query_auc * pair_count
        dataset_totals[dataset] += pair_count
    dataset_auc = {
        dataset: dataset_wins[dataset] / dataset_totals[dataset]
        for dataset in sorted(dataset_totals)
        if dataset_totals[dataset] > 0
    }
    return {
        'dataset_auc': dataset_auc,
        'pair_count': total,
        'query_count': len(query_aucs),
        'query_macro_auc': mean(query_aucs),
        'query_pairwise_auc': wins / total if total else None,
    }


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def summarize_oracle_slots(
    rows: list[dict[str, Any]],
    *,
    preserve_top_k: int,
    top_k: int,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[query_key(row)].append(row)
    baseline_hits = 0
    candidate_hits = 0
    oracle_extra_hits = 0
    positive_count = 0
    query_recall_deltas = []
    for query_rows in grouped.values():
        positives = [
            str(row['doc_id'])
            for row in query_rows
            if row.get('label') == 1
        ]
        if not positives:
            continue
        positive_set = set(positives)
        positive_count += len(positive_set)
        top_docs = {
            str(row['doc_id'])
            for row in query_rows
            if (
                rank_value(row, 'fused_rank') is not None
                and rank_value(row, 'fused_rank') <= top_k
            )
        }
        candidate_docs = {
            str(row['doc_id'])
            for row in query_rows
            if row.get('candidate_present') is not False
        }
        under_positive_docs = positive_set - top_docs
        tail_negative_slots = sum(
            1
            for row in query_rows
            if (
                row.get('label') != 1
                and rank_value(row, 'fused_rank') is not None
                and preserve_top_k < rank_value(row, 'fused_rank') <= top_k
            )
        )
        extra_hits = min(
            len(under_positive_docs & candidate_docs),
            tail_negative_slots,
        )
        current_hits = len(positive_set & top_docs)
        baseline_hits += current_hits
        candidate_hits += len(positive_set & candidate_docs)
        oracle_extra_hits += extra_hits
        query_recall_deltas.append(extra_hits / len(positive_set))
    return {
        'candidate_recall': (
            candidate_hits / positive_count if positive_count else 0.0
        ),
        'oracle_extra_hits': oracle_extra_hits,
        'oracle_recall_delta_micro': (
            oracle_extra_hits / positive_count if positive_count else 0.0
        ),
        'oracle_recall_delta_query_mean': mean(query_recall_deltas) or 0.0,
        'positive_count': positive_count,
        'top100_recall': baseline_hits / positive_count if positive_count else 0.0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    validate_args(args)
    rows = load_rows(args.input_jsonl)
    examples = group_examples(
        rows,
        bottom_start_rank=args.bottom_start_rank,
        top_k=args.top_k,
    )
    feature_rows = {}
    for feature in FEATURES:
        feature_rows[feature] = {
            'global': summarize_feature_global(
                rows,
                feature=feature,
                bottom_start_rank=args.bottom_start_rank,
                top_k=args.top_k,
            ),
            'query_pairwise': summarize_feature_query_pairwise(
                examples,
                feature=feature,
            ),
        }
    oracle = {
        str(preserve_top_k): summarize_oracle_slots(
            rows,
            preserve_top_k=preserve_top_k,
            top_k=args.top_k,
        )
        for preserve_top_k in parse_int_csv(args.oracle_preserve_top_k)
    }
    best_feature = best_feature_name(feature_rows)
    payload = {
        'bottom_start_rank': args.bottom_start_rank,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_rows': feature_rows,
        'input_jsonl': [str(path) for path in args.input_jsonl],
        'oracle_bottom_slot': oracle,
        'recommendation': recommendation(feature_rows, oracle),
        'schema': 'm611_score_separability_v1',
        'selected_feature': best_feature,
        'top_k': args.top_k,
    }
    output_json = args.output_json or args.output_root / 'm611_score_separability.json'
    output_md = args.output_md or args.output_root / 'm611_score_separability.md'
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def best_feature_name(feature_rows: dict[str, dict[str, Any]]) -> str:
    def key(item: tuple[str, dict[str, Any]]) -> tuple[float, float]:
        pair_auc = item[1]['query_pairwise']['query_pairwise_auc']
        global_auc = item[1]['global']['auc']
        return (
            float(pair_auc) if pair_auc is not None else -1.0,
            float(global_auc) if global_auc is not None else -1.0,
        )

    return max(feature_rows.items(), key=key)[0]


def recommendation(
    feature_rows: dict[str, dict[str, Any]],
    oracle: dict[str, dict[str, Any]],
) -> str:
    best = feature_rows[best_feature_name(feature_rows)]
    pair_auc = best['query_pairwise']['query_pairwise_auc'] or 0.0
    max_oracle = max(
        row['oracle_recall_delta_query_mean']
        for row in oracle.values()
    )
    if pair_auc < 0.55:
        return 'return_to_score_calibration_low_separability'
    if max_oracle < 0.001:
        return 'stop_bottom_slot_admission_low_ceiling'
    if pair_auc < 0.62:
        return 'weak_separability_diagnostic_only'
    return 'continue_guarded_admission_with_native_replay'


def fmt(value: float | None) -> str:
    if value is None:
        return 'n/a'
    return f'{value:.6f}'


def signed(value: float | None) -> str:
    if value is None:
        return 'n/a'
    return f'{value:+.6f}'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M611 Score Separability Audit',
        '',
        f"- Recommendation: `{payload['recommendation']}`",
        f"- Selected feature: `{payload['selected_feature']}`",
        f"- Top-k: `{payload['top_k']}`",
        f"- Bottom negative rank window: "
        f"`{payload['bottom_start_rank']}..{payload['top_k']}`",
        '',
        '## Feature Separability',
        '',
        '| Feature | Global AUC | Query-pair AUC | Query macro AUC | Pos mean | Neg mean | Pairs |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    feature_items = sorted(
        payload['feature_rows'].items(),
        key=lambda item: (
            item[1]['query_pairwise']['query_pairwise_auc'] or -1.0,
            item[1]['global']['auc'] or -1.0,
        ),
        reverse=True,
    )
    for feature, row in feature_items:
        global_row = row['global']
        pair_row = row['query_pairwise']
        lines.append(
            f"| `{feature}` | {fmt(global_row['auc'])} | "
            f"{fmt(pair_row['query_pairwise_auc'])} | "
            f"{fmt(pair_row['query_macro_auc'])} | "
            f"{fmt(global_row['positive_mean'])} | "
            f"{fmt(global_row['negative_mean'])} | "
            f"{pair_row['pair_count']} |"
        )

    lines.extend([
        '',
        '## Bottom-Slot Oracle Ceiling',
        '',
        '| Preserve top-k | Top100 recall | Candidate recall | Oracle dRecall micro | Oracle dRecall query mean | Extra hits |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for preserve_top_k, row in payload['oracle_bottom_slot'].items():
        lines.append(
            f"| {preserve_top_k} | {row['top100_recall']:.6f} | "
            f"{row['candidate_recall']:.6f} | "
            f"{row['oracle_recall_delta_micro']:.6f} | "
            f"{row['oracle_recall_delta_query_mean']:.6f} | "
            f"{row['oracle_extra_hits']} |"
        )

    selected = payload['selected_feature']
    dataset_auc = (
        payload['feature_rows'][selected]['query_pairwise']['dataset_auc']
    )
    lines.extend([
        '',
        f'## Dataset AUC For `{selected}`',
        '',
        '| Dataset | Query-pair AUC |',
        '| --- | ---: |',
    ])
    for dataset, value in dataset_auc.items():
        lines.append(f"| `{dataset}` | {fmt(value)} |")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    payload = run(parse_args())
    selected = payload['selected_feature']
    selected_row = payload['feature_rows'][selected]
    print(json.dumps({
        'output_recommendation': payload['recommendation'],
        'selected_feature': selected,
        'selected_global_auc': selected_row['global']['auc'],
        'selected_query_pairwise_auc': (
            selected_row['query_pairwise']['query_pairwise_auc']
        ),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
