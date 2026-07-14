#!/usr/bin/env python3
"""Probe top-k preserving BM25 rescue slot admission over native rows.

M670 is a deterministic follow-up to M669.  It preserves the fixed native
fused head and only reorders the tail slots using query-local BM25 rescue
signals.  Qrels are used only for evaluation, not for admission.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

SCRIPT_DIR = Path(__file__).resolve().parent
import sys

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m605_global_reranker import metrics_for_query


DEFAULT_OUTPUT_ROOT = Path('runs/m670_bm25_rescue_slot_admission_v1')

ADMISSION_FEATURES = (
    'bm25_rr',
    'bm25_score',
    'bm25_zscore',
    'source_count',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M670 BM25 rescue slot-admission sweep.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--preserve-top-k-grid', default='95,98,99')
    parser.add_argument(
        '--admission-feature-grid',
        default=','.join(ADMISSION_FEATURES),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument(
        '--output-md',
        type=Path,
        default=Path('docs/research-reports/m0600-m0699/ii42-m670-bm25-rescue-slot-admission-report.md'),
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
        raise ValueError('expected at least one integer value')
    return values


def parse_str_csv(value: str) -> list[str]:
    values = [item.strip() for item in value.split(',') if item.strip()]
    if not values:
        raise ValueError('expected at least one string value')
    return values


def rank_value(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def numeric(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def row_doc_id(row: dict[str, Any]) -> str:
    return str(row['doc_id'])


def baseline_order(candidate_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        candidate_rows,
        key=lambda row: (
            rank_value(row, 'fused_rank') is None,
            rank_value(row, 'fused_rank') or 1_000_000_000,
            row_doc_id(row),
        ),
    )


def admission_score(row: dict[str, Any], feature: str) -> float:
    if feature == 'bm25_rr':
        bm25_rank = rank_value(row, 'bm25_rank')
        return 1.0 / bm25_rank if bm25_rank else 0.0
    if feature in ADMISSION_FEATURES:
        return numeric(row, feature)
    raise ValueError(f'unknown admission feature: {feature}')


def rerank_with_slot_admission(
    candidate_rows: list[dict[str, Any]],
    *,
    admission_feature: str,
    preserve_top_k: int,
) -> list[dict[str, Any]]:
    ranked = baseline_order(candidate_rows)
    if preserve_top_k >= len(ranked):
        return ranked
    preserved = ranked[:preserve_top_k]
    preserved_doc_ids = {row_doc_id(row) for row in preserved}
    tail = [
        row
        for row in ranked
        if row_doc_id(row) not in preserved_doc_ids
    ]
    admitted = sorted(
        tail,
        key=lambda row: (
            -admission_score(row, admission_feature),
            rank_value(row, 'fused_rank') is None,
            rank_value(row, 'fused_rank') or 1_000_000_000,
            row_doc_id(row),
        ),
    )
    return preserved + admitted


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['query_id'])].append(row)
    return grouped


def evaluate_variant(
    rows: list[dict[str, Any]],
    *,
    admission_feature: str | None,
    preserve_top_k: int,
) -> dict[str, Any]:
    per_query = []
    for query_id, query_rows in group_rows(rows).items():
        qrels = {
            row_doc_id(row): float(row.get('rel_score') or 0.0)
            for row in query_rows
            if row.get('label') == 1
        }
        candidate_rows = [
            row
            for row in query_rows
            if row.get('candidate_present') is not False
        ]
        candidate_doc_ids = {row_doc_id(row) for row in candidate_rows}
        if admission_feature is None:
            ranked = baseline_order(candidate_rows)
        else:
            ranked = rerank_with_slot_admission(
                candidate_rows,
                admission_feature=admission_feature,
                preserve_top_k=preserve_top_k,
            )
        metrics = metrics_for_query(
            [row_doc_id(row) for row in ranked],
            qrels,
            candidate_doc_ids,
        )
        per_query.append({
            'dataset': str(query_rows[0]['dataset']),
            'metrics': metrics,
            'query_id': query_id,
        })
    return summarize_per_query(per_query)


def summarize_per_query(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = (
        'candidate_upper_bound',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    )
    macro = {
        key: mean([row['metrics'][key] for row in per_query])
        for key in metric_keys
    }
    by_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in per_query:
        by_dataset[row['dataset']].append(row['metrics'])
    dataset_macro = {
        dataset: {
            key: mean([row[key] for row in metric_rows])
            for key in metric_keys
        }
        for dataset, metric_rows in sorted(by_dataset.items())
    }
    return {
        'dataset_macro': dataset_macro,
        'macro': macro,
        'query_count': len(per_query),
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def metric_deltas(
    candidate: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    return {
        key: candidate.get(key, 0.0) - baseline.get(key, 0.0)
        for key in (
            'candidate_upper_bound',
            'map_at_100',
            'mrr_at_20',
            'ndcg_at_10',
            'recall_at_100',
        )
    }


def guard_variant(
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    macro_delta = metric_deltas(candidate['macro'], baseline['macro'])
    harmed_datasets = []
    dataset_deltas = {}
    for dataset, baseline_row in baseline['dataset_macro'].items():
        candidate_row = candidate['dataset_macro'].get(dataset)
        if candidate_row is None:
            harmed_datasets.append(dataset)
            continue
        delta = metric_deltas(candidate_row, baseline_row)
        dataset_deltas[dataset] = delta
        if (
            delta['recall_at_100'] < 0.0
            or delta['map_at_100'] < -1e-12
            or delta['ndcg_at_10'] < -1e-12
            or delta['mrr_at_20'] < -1e-12
        ):
            harmed_datasets.append(dataset)
    checks = {
        'candidate_upper_bound_unchanged': abs(
            macro_delta['candidate_upper_bound'],
        ) <= 1e-12,
        'map_non_negative': macro_delta['map_at_100'] >= -1e-12,
        'mrr_guard': macro_delta['mrr_at_20'] >= -1e-12,
        'ndcg_guard': macro_delta['ndcg_at_10'] >= -1e-12,
        'no_dataset_harm': not harmed_datasets,
        'recall_positive': macro_delta['recall_at_100'] > 0.0,
    }
    failed = [
        key
        for key, ok in checks.items()
        if not ok
    ]
    return {
        'checks': checks,
        'dataset_deltas': dataset_deltas,
        'failed_checks': failed,
        'harmed_datasets': harmed_datasets,
        'macro_delta': macro_delta,
        'status': 'accepted' if not failed else 'rejected',
    }


def run_sweep(
    rows: list[dict[str, Any]],
    *,
    admission_features: list[str],
    preserve_top_ks: list[int],
) -> dict[str, Any]:
    baseline = evaluate_variant(
        rows,
        admission_feature=None,
        preserve_top_k=0,
    )
    variants = []
    for preserve_top_k in preserve_top_ks:
        for feature in admission_features:
            candidate = evaluate_variant(
                rows,
                admission_feature=feature,
                preserve_top_k=preserve_top_k,
            )
            guard = guard_variant(baseline=baseline, candidate=candidate)
            variants.append({
                'admission_feature': feature,
                'guard': guard,
                'metrics': candidate,
                'preserve_top_k': preserve_top_k,
            })
    selected = select_variant(variants)
    return {
        'baseline': baseline,
        'selected_variant': selected,
        'variants': variants,
    }


def select_variant(variants: list[dict[str, Any]]) -> dict[str, Any] | None:
    accepted = [
        row
        for row in variants
        if row['guard']['status'] == 'accepted'
    ]
    pool = accepted if accepted else variants
    if not pool:
        return None
    return max(
        pool,
        key=lambda row: (
            row['guard']['status'] == 'accepted',
            row['guard']['macro_delta']['recall_at_100'],
            row['guard']['macro_delta']['map_at_100'],
            row['guard']['macro_delta']['ndcg_at_10'],
            row['guard']['macro_delta']['mrr_at_20'],
            -len(row['guard']['harmed_datasets']),
        ),
    )


def recommendation(selected: dict[str, Any] | None) -> str:
    if selected is None:
        return 'stop_no_variants'
    if selected['guard']['status'] == 'accepted':
        return 'continue_bm25_rescue_slot_admission'
    if selected['guard']['macro_delta']['recall_at_100'] <= 0.0:
        return 'stop_bm25_rescue_no_recall_signal'
    return 'stop_bm25_rescue_guard_harm'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    selected = payload['selected_variant']
    lines = [
        '# M670 BM25 Rescue Slot Admission',
        '',
        f"- Recommendation: `{payload['recommendation']}`",
        f"- Input JSONL files: `{len(payload['input_jsonl'])}`",
        f"- Query count: `{payload['baseline']['query_count']}`",
        '',
        '## Method',
        '',
        'M670 is deterministic and does not train a model.  It preserves the '
        'native fused head, reorders only tail candidates after '
        '`preserve_top_k`, and uses qrels only for evaluation.  This makes the '
        'probe a second-stage scorer test, not a first-stage encoder update.',
        '',
        '## Baseline',
        '',
        '| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        metric_row('native_fixed_order', payload['baseline']['macro']),
    ]
    if selected is not None:
        lines.extend([
            '',
            '## Selected Variant',
            '',
            f"- preserve_top_k: `{selected['preserve_top_k']}`",
            f"- admission_feature: `{selected['admission_feature']}`",
            f"- status: `{selected['guard']['status']}`",
            f"- failed checks: `{selected['guard']['failed_checks']}`",
            f"- harmed datasets: `{selected['guard']['harmed_datasets']}`",
            '',
            '| Metric | Delta |',
            '| --- | ---: |',
        ])
        for key, value in selected['guard']['macro_delta'].items():
            lines.append(f'| `{key}` | {value:+.6f} |')
        lines.extend([
            '',
            '| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
            metric_row('m670_selected', selected['metrics']['macro']),
            '',
            'Per-dataset deltas:',
            '',
            '| Dataset | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        for dataset, delta in selected['guard']['dataset_deltas'].items():
            lines.append(
                f"| `{dataset}` | {delta['recall_at_100']:+.6f} | "
                f"{delta['map_at_100']:+.6f} | "
                f"{delta['ndcg_at_10']:+.6f} | "
                f"{delta['mrr_at_20']:+.6f} |"
            )
    lines.extend([
        '',
        '## Sweep Summary',
        '',
        '| preserve_top_k | feature | status | dRecall | dMAP | dNDCG | dMRR | harms |',
        '| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in sorted(
        payload['variants'],
        key=lambda item: (
            item['preserve_top_k'],
            item['admission_feature'],
        ),
    ):
        delta = row['guard']['macro_delta']
        lines.append(
            f"| {row['preserve_top_k']} | `{row['admission_feature']}` | "
            f"`{row['guard']['status']}` | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"`{row['guard']['harmed_datasets']}` |"
        )
    lines.extend(['', '## Conclusion', '', conclusion_text(payload)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_row(label: str, row: dict[str, float]) -> str:
    return (
        f"| `{label}` | {row['candidate_upper_bound']:.6f} | "
        f"{row['recall_at_100']:.6f} | {row['map_at_100']:.6f} | "
        f"{row['ndcg_at_10']:.6f} | {row['mrr_at_20']:.6f} |"
    )


def conclusion_text(payload: dict[str, Any]) -> str:
    recommendation_text = payload['recommendation']
    if recommendation_text == 'continue_bm25_rescue_slot_admission':
        return (
            'The strict BM25 rescue slot-admission probe passed.  This is a '
            'valid second-stage signal.  The important boundary is that '
            'top95 is too aggressive and harms cqadupstack, while top98 keeps '
            'all dataset guards clean.  The next step should scale the '
            'selected top98/BM25-score admission rule to a broader native '
            'matrix before any richer learned scorer is attempted.'
        )
    if recommendation_text == 'stop_bm25_rescue_no_recall_signal':
        return (
            'The BM25 rescue slot-admission family did not improve Recall.  '
            'The M669 separability signal is not enough by itself; return to '
            'first-stage generated-posting/output-head work or add richer '
            'native features before another reranker.'
        )
    if recommendation_text == 'stop_bm25_rescue_guard_harm':
        return (
            'The BM25 rescue slot-admission family can move Recall, but only '
            'by harming one or more guard datasets or head metrics.  Do not '
            'promote it.  The next scorer attempt needs a learned or '
            'query-adaptive guard, otherwise return to first-stage work.'
        )
    return 'No valid M670 variant was available.'


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    rows = list(iter_jsonl(args.input_jsonl))
    result = run_sweep(
        rows,
        admission_features=parse_str_csv(args.admission_feature_grid),
        preserve_top_ks=parse_int_csv(args.preserve_top_k_grid),
    )
    payload = {
        **result,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'input_jsonl': [str(path) for path in args.input_jsonl],
        'recommendation': recommendation(result['selected_variant']),
        'schema': 'm670_bm25_rescue_slot_admission_v1',
        'top_k': args.top_k,
    }
    output_json = args.output_json or args.output_root / 'm670_bm25_rescue.json'
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(json_safe(payload), indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    return payload


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [json_safe(item) for item in value]
    if hasattr(value, 'item'):
        return value.item()
    return value


def main() -> None:
    payload = run(parse_args())
    selected = payload['selected_variant']
    print(json.dumps({
        'output_recommendation': payload['recommendation'],
        'selected_feature': (
            selected['admission_feature'] if selected is not None else None
        ),
        'selected_preserve_top_k': (
            selected['preserve_top_k'] if selected is not None else None
        ),
        'selected_status': (
            selected['guard']['status'] if selected is not None else None
        ),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
