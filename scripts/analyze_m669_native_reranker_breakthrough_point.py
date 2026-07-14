#!/usr/bin/env python3
"""Analyze native reranker failure modes before starting another scorer run.

M669 does not train a model.  It consolidates the existing M604 native
candidate rows, M605 reranker sweeps, and optional M611 separability audit to
decide whether the current native scorer feature family is worth extending.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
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
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Summarize M604/M605/M611 native reranker failure modes.',
    )
    parser.add_argument('--m604-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--m605-summary-json', type=Path, action='append')
    parser.add_argument('--m611-json', type=Path)
    parser.add_argument('--bottom-start-rank', type=int, default=80)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--oracle-preserve-top-k', default='95,98,99')
    parser.add_argument(
        '--output-json',
        type=Path,
        default=Path('runs/m669_native_reranker_breakthrough_v1/m669.json'),
    )
    parser.add_argument(
        '--output-md',
        type=Path,
        default=Path('docs/research-reports/m0600-m0699/ii42-m669-native-reranker-breakthrough-report.md'),
    )
    return parser.parse_args()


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


def parse_int_csv(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(',') if item.strip()]
    if not values:
        raise ValueError('expected at least one preserve-top-k value')
    return values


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


def positive_category(row: dict[str, Any], *, top_k: int) -> str:
    if row.get('candidate_present') is False:
        return 'candidate_miss'
    fused_rank = rank_value(row, 'fused_rank')
    if fused_rank is not None and fused_rank <= top_k:
        return 'top100_hit'
    return 'candidate_present_under_ranked'


def is_under_ranked_positive(row: dict[str, Any], *, top_k: int) -> bool:
    return row.get('label') == 1 and positive_category(row, top_k=top_k) == (
        'candidate_present_under_ranked'
    )


def is_bottom_negative(
    row: dict[str, Any],
    *,
    bottom_start_rank: int,
    top_k: int,
) -> bool:
    if row.get('candidate_present') is False or row.get('label') == 1:
        return False
    fused_rank = rank_value(row, 'fused_rank')
    return (
        fused_rank is not None
        and bottom_start_rank <= fused_rank <= top_k
    )


def auc_from_values(positives: list[float], negatives: list[float]) -> float | None:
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


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def query_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['dataset']), str(row['query_id'])


def summarize_gaps(
    rows: list[dict[str, Any]],
    *,
    top_k: int,
) -> dict[str, Any]:
    by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    positive_count = 0
    bm25_rescue_only = Counter()
    semantic_only = Counter()
    for row in rows:
        if row.get('label') != 1:
            continue
        dataset = str(row['dataset'])
        category = positive_category(row, top_k=top_k)
        by_dataset[dataset][category] += 1
        positive_count += 1
        if row.get('candidate_present') is not False:
            if row.get('bm25_rank') is not None and row.get('p1_rank') is None:
                bm25_rescue_only[dataset] += 1
            if row.get('p1_rank') is not None and row.get('bm25_rank') is None:
                semantic_only[dataset] += 1

    dataset_rows = {}
    weighted = Counter()
    for dataset, counts in sorted(by_dataset.items()):
        total = sum(counts.values())
        weighted.update(counts)
        dataset_rows[dataset] = {
            'bm25_rescue_only': bm25_rescue_only[dataset],
            'candidate_miss': counts['candidate_miss'],
            'candidate_miss_rate': rate(counts['candidate_miss'], total),
            'positive_count': total,
            'semantic_only': semantic_only[dataset],
            'top100_hit': counts['top100_hit'],
            'top100_hit_rate': rate(counts['top100_hit'], total),
            'under_ranked': counts['candidate_present_under_ranked'],
            'under_ranked_rate': rate(
                counts['candidate_present_under_ranked'],
                total,
            ),
        }
    return {
        'dataset': dataset_rows,
        'positive_count': positive_count,
        'weighted': {
            'candidate_miss': weighted['candidate_miss'],
            'candidate_miss_rate': rate(weighted['candidate_miss'], positive_count),
            'top100_hit': weighted['top100_hit'],
            'top100_hit_rate': rate(weighted['top100_hit'], positive_count),
            'under_ranked': weighted['candidate_present_under_ranked'],
            'under_ranked_rate': rate(
                weighted['candidate_present_under_ranked'],
                positive_count,
            ),
        },
    }


def rate(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def summarize_feature_separability(
    rows: list[dict[str, Any]],
    *,
    bottom_start_rank: int,
    top_k: int,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get('candidate_present') is False:
            continue
        grouped[query_key(row)].append(row)

    feature_rows = {}
    for feature in FEATURES:
        query_aucs = []
        wins = 0.0
        pair_count = 0
        dataset_wins = defaultdict(float)
        dataset_pairs = defaultdict(int)
        for dataset_query, query_rows in grouped.items():
            dataset = dataset_query[0]
            positives = [
                value
                for row in query_rows
                if is_under_ranked_positive(row, top_k=top_k)
                for value in [numeric(row, feature)]
                if value is not None
            ]
            negatives = [
                value
                for row in query_rows
                if is_bottom_negative(
                    row,
                    bottom_start_rank=bottom_start_rank,
                    top_k=top_k,
                )
                for value in [numeric(row, feature)]
                if value is not None
            ]
            auc = auc_from_values(positives, negatives)
            if auc is None:
                continue
            pairs = len(positives) * len(negatives)
            query_aucs.append(auc)
            wins += auc * pairs
            pair_count += pairs
            dataset_wins[dataset] += auc * pairs
            dataset_pairs[dataset] += pairs
        feature_rows[feature] = {
            'dataset_auc': {
                dataset: dataset_wins[dataset] / dataset_pairs[dataset]
                for dataset in sorted(dataset_pairs)
                if dataset_pairs[dataset] > 0
            },
            'pair_count': pair_count,
            'query_macro_auc': mean(query_aucs),
            'query_pairwise_auc': wins / pair_count if pair_count else None,
        }
    selected = best_feature(feature_rows)
    return {
        'features': feature_rows,
        'selected_feature': selected,
        'selected_query_pairwise_auc': (
            feature_rows[selected]['query_pairwise_auc'] if selected else None
        ),
    }


def best_feature(feature_rows: dict[str, dict[str, Any]]) -> str:
    return max(
        feature_rows,
        key=lambda feature: feature_rows[feature]['query_pairwise_auc'] or -1.0,
    )


def summarize_oracle_slots(
    rows: list[dict[str, Any]],
    *,
    preserve_top_ks: list[int],
    top_k: int,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[query_key(row)].append(row)
    output = {}
    for preserve_top_k in preserve_top_ks:
        positive_count = 0
        baseline_hits = 0
        candidate_hits = 0
        extra_hits = 0
        for query_rows in grouped.values():
            positive_docs = {
                str(row['doc_id'])
                for row in query_rows
                if row.get('label') == 1
            }
            if not positive_docs:
                continue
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
            tail_negative_slots = sum(
                1
                for row in query_rows
                if (
                    row.get('label') != 1
                    and rank_value(row, 'fused_rank') is not None
                    and preserve_top_k < rank_value(row, 'fused_rank') <= top_k
                )
            )
            positive_count += len(positive_docs)
            baseline_hits += len(positive_docs & top_docs)
            candidate_hits += len(positive_docs & candidate_docs)
            extra_hits += min(
                len((positive_docs - top_docs) & candidate_docs),
                tail_negative_slots,
            )
        output[str(preserve_top_k)] = {
            'candidate_recall': rate(candidate_hits, positive_count),
            'oracle_extra_hits': extra_hits,
            'oracle_recall_delta': rate(extra_hits, positive_count),
            'positive_count': positive_count,
            'top100_recall': rate(baseline_hits, positive_count),
        }
    return output


def summarize_m605(paths: list[Path] | None) -> dict[str, Any]:
    rows = []
    if not paths:
        return {
            'accepted_count': 0,
            'best_map_delta': None,
            'best_recall_delta': None,
            'harmed_guard_datasets': {},
            'row_count': 0,
            'status_counts': {},
        }
    for path in paths:
        payload = json.loads(path.read_text(encoding='utf-8'))
        for row in payload.get('rows', []):
            row = dict(row)
            row['summary_path'] = str(path)
            rows.append(row)
    harmed = Counter()
    status_counts = Counter()
    accepted_count = 0
    best_recall = None
    best_map = None
    for row in rows:
        status_counts[str(row.get('status', 'unknown'))] += 1
        if row.get('accepted') is True:
            accepted_count += 1
        for dataset in row.get('harmed_guard_datasets') or []:
            harmed[str(dataset)] += 1
        delta = row.get('delta') or {}
        best_recall = max_optional(best_recall, delta.get('recall_at_100'))
        best_map = max_optional(best_map, delta.get('map_at_100'))
    return {
        'accepted_count': accepted_count,
        'best_map_delta': best_map,
        'best_recall_delta': best_recall,
        'harmed_guard_datasets': dict(sorted(harmed.items())),
        'row_count': len(rows),
        'status_counts': dict(sorted(status_counts.items())),
    }


def max_optional(current: float | None, value: Any) -> float | None:
    if not isinstance(value, int | float):
        return current
    value = float(value)
    return value if current is None else max(current, value)


def summarize_m611(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding='utf-8'))
    selected = payload.get('selected_feature')
    selected_auc = None
    if selected:
        selected_auc = (
            payload.get('feature_rows', {})
            .get(selected, {})
            .get('query_pairwise', {})
            .get('query_pairwise_auc')
        )
    return {
        'recommendation': payload.get('recommendation'),
        'selected_feature': selected,
        'selected_query_pairwise_auc': selected_auc,
    }


def make_recommendation(
    *,
    gap: dict[str, Any],
    m605: dict[str, Any],
    separability: dict[str, Any],
) -> str:
    under_ranked_rate = gap['weighted']['under_ranked_rate']
    miss_rate = gap['weighted']['candidate_miss_rate']
    best_auc = separability['selected_query_pairwise_auc'] or 0.0
    if under_ranked_rate <= miss_rate:
        return 'return_to_first_stage_candidate_generation'
    if m605['accepted_count'] > 0:
        return 'scale_accepted_native_reranker'
    if best_auc < 0.55:
        return 'do_not_continue_current_feature_reranker'
    return 'try_strict_preserve_topk_native_reranker'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    gap = payload['gap_summary']['weighted']
    sep = payload['feature_separability']
    m605 = payload['m605_summary']
    lines = [
        '# M669 Native Reranker Breakthrough Audit',
        '',
        f"- Recommendation: `{payload['recommendation']}`",
        f"- M604 inputs: `{len(payload['input_m604_jsonl'])}`",
        f"- Positive qrels rows: `{payload['gap_summary']['positive_count']}`",
        '',
        '## Gap Shape',
        '',
        '| Category | Count | Rate |',
        '| --- | ---: | ---: |',
        f"| top100 hit | {gap['top100_hit']} | {gap['top100_hit_rate']:.6f} |",
        f"| under-ranked | {gap['under_ranked']} | "
        f"{gap['under_ranked_rate']:.6f} |",
        f"| candidate miss | {gap['candidate_miss']} | "
        f"{gap['candidate_miss_rate']:.6f} |",
        '',
        'Per dataset:',
        '',
        '| Dataset | Positives | Top100 hit | Under-ranked | Candidate miss |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['gap_summary']['dataset'].items():
        lines.append(
            f"| `{dataset}` | {row['positive_count']} | "
            f"{row['top100_hit_rate']:.6f} | "
            f"{row['under_ranked_rate']:.6f} | "
            f"{row['candidate_miss_rate']:.6f} |"
        )
    lines.extend([
        '',
        '## Feature Separability',
        '',
        f"- Selected feature: `{sep['selected_feature']}`",
        f"- Selected query-pair AUC: "
        f"`{fmt(sep['selected_query_pairwise_auc'])}`",
        '',
        '| Feature | Query-pair AUC | Pairs |',
        '| --- | ---: | ---: |',
    ])
    feature_items = sorted(
        sep['features'].items(),
        key=lambda item: item[1]['query_pairwise_auc'] or -1.0,
        reverse=True,
    )
    for feature, row in feature_items:
        lines.append(
            f"| `{feature}` | {fmt(row['query_pairwise_auc'])} | "
            f"{row['pair_count']} |"
        )
    lines.extend([
        '',
        '## M605 Sweep Summary',
        '',
        f"- Tried rows: `{m605['row_count']}`",
        f"- Accepted rows: `{m605['accepted_count']}`",
        f"- Best Recall@100 delta: `{fmt(m605['best_recall_delta'])}`",
        f"- Best MAP@100 delta: `{fmt(m605['best_map_delta'])}`",
        f"- Harmed guard datasets: "
        f"`{json.dumps(m605['harmed_guard_datasets'], sort_keys=True)}`",
        '',
        '## M611 Reference',
        '',
        f"- Recommendation: "
        f"`{(payload['m611_summary'] or {}).get('recommendation')}`",
        f"- Selected feature: "
        f"`{(payload['m611_summary'] or {}).get('selected_feature')}`",
        f"- Selected query-pair AUC: "
        f"`{fmt((payload['m611_summary'] or {}).get('selected_query_pairwise_auc'))}`",
        '',
        '## Bottom-Slot Oracle',
        '',
        '| Preserve top-k | Top100 recall | Candidate recall | Oracle dRecall | Extra hits |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ])
    for preserve_top_k, row in payload['bottom_slot_oracle'].items():
        lines.append(
            f"| {preserve_top_k} | {row['top100_recall']:.6f} | "
            f"{row['candidate_recall']:.6f} | "
            f"{row['oracle_recall_delta']:.6f} | "
            f"{row['oracle_extra_hits']} |"
        )
    lines.extend([
        '',
        '## Conclusion',
        '',
        conclusion_text(payload),
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def fmt(value: float | None) -> str:
    return 'n/a' if value is None else f'{value:.6f}'


def conclusion_text(payload: dict[str, Any]) -> str:
    recommendation = payload['recommendation']
    if recommendation == 'do_not_continue_current_feature_reranker':
        return (
            'The native candidate pool still contains recoverable positives, '
            'but the current M605 feature family is too weak and unstable. '
            'Do not continue another shallow global reranker over the same '
            'features.  The next scorer attempt must add a stricter '
            'M668-style preserve-top-k gate and richer native features such '
            'as atom overlap, idf-weighted atom hits, term coverage, and a '
            'dense/vector score if available.  If those features are not '
            'available in the native path, return to first-stage generated '
            'posting/output-head training.'
        )
    if recommendation == 'try_strict_preserve_topk_native_reranker':
        return (
            'There is enough query-local separability to justify one guarded '
            'native reranker, but the signal is narrow.  The selected feature '
            'is BM25 reciprocal rank, while fused/P1 scores are effectively '
            'anti-separable in the bottom-slot comparison because the target '
            'positives are already below the current fused top100.  The next '
            'experiment should therefore be a top95-preserving BM25-rescue '
            'slot-admission test, not a free global top1000 reranker.  It must '
            'pass per-dataset regression gates, especially on cqadupstack.'
        )
    if recommendation == 'return_to_first_stage_candidate_generation':
        return (
            'Candidate misses are at least as large as under-ranked positives. '
            'The next useful work is first-stage candidate generation, not a '
            'reranker.'
        )
    return 'An accepted native reranker exists and should be scaled carefully.'


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    rows = list(iter_jsonl(args.m604_jsonl))
    gap = summarize_gaps(rows, top_k=args.top_k)
    separability = summarize_feature_separability(
        rows,
        bottom_start_rank=args.bottom_start_rank,
        top_k=args.top_k,
    )
    m605 = summarize_m605(args.m605_summary_json)
    payload = {
        'bottom_slot_oracle': summarize_oracle_slots(
            rows,
            preserve_top_ks=parse_int_csv(args.oracle_preserve_top_k),
            top_k=args.top_k,
        ),
        'bottom_start_rank': args.bottom_start_rank,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_separability': separability,
        'gap_summary': gap,
        'input_m604_jsonl': [str(path) for path in args.m604_jsonl],
        'm605_summary': m605,
        'm611_summary': summarize_m611(args.m611_json),
        'recommendation': make_recommendation(
            gap=gap,
            m605=m605,
            separability=separability,
        ),
        'schema': 'm669_native_reranker_breakthrough_audit_v1',
        'top_k': args.top_k,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    return payload


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({
        'output_recommendation': payload['recommendation'],
        'selected_feature': payload['feature_separability']['selected_feature'],
        'selected_query_pairwise_auc': (
            payload['feature_separability']['selected_query_pairwise_auc']
        ),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
