#!/usr/bin/env python3
"""M1197 hard-row candidate movement audit.

M1196 showed that threshold-only veto tuning does not fix the macro contract.
This script inspects the actual top100 movement on hard rows before another
gate/proposal iteration.  It reruns only focused native DB queries and does not
train a new model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1189_context_delta_overlap_gate import built_in_variants
from audit_m1190_qrels_free_risk_feature_gate import docs_and_rows_for_variant
from audit_m1191_damage_veto_gate import harm_label
from audit_m1191_damage_veto_gate import load_examples
from audit_m1192_damage_veto_row_audit import cv_predictions
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows
from audit_m676_generated_posting_delta_feasibility import top_overlap
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_INPUT_JSON = Path(
    'runs/m1190_qrels_free_risk_feature_gate_v1/'
    'm1190_qrels_free_risk_feature_gate.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1197_candidate_movement_audit_v1')
FOCUS_DATASETS = ('cqadupstack', 'scidocs', 'webis-touche2020')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit candidate movement on M1191/M1196 hard rows.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--input-json', type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--focus-datasets', default=','.join(FOCUS_DATASETS))
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--harm-mode', default='utility_or_cub')
    parser.add_argument('--model', default='logistic')
    parser.add_argument('--top-examples-per-dataset', type=int, default=6)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def safe_mean(values: list[float | None]) -> float:
    clean = [value for value in values if value is not None]
    return mean(clean)


def source_row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['doc_id']): row for row in rows}


def source_share(rows: list[dict[str, Any]], source: str) -> float:
    if not rows:
        return 0.0
    return mean([
        1.0 if row.get(f'{source}_rank') is not None else 0.0
        for row in rows
    ])


def dual_share(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    return mean([
        1.0 if (
            row.get('bm25_rank') is not None
            and row.get('p1_rank') is not None
        ) else 0.0
        for row in rows
    ])


def source_stats(
    docs: list[str],
    row_map: dict[str, dict[str, Any]],
) -> dict[str, float]:
    rows = [row_map.get(doc_id, {}) for doc_id in docs]
    return {
        'bm25_only_share': mean([
            1.0 if (
                row.get('bm25_rank') is not None
                and row.get('p1_rank') is None
            ) else 0.0
            for row in rows
        ]) if rows else 0.0,
        'bm25_rank_mean': safe_mean([
            finite(row.get('bm25_rank')) for row in rows
        ]),
        'dual_share': dual_share(rows),
        'fused_rank_mean': safe_mean([
            finite(row.get('fused_rank')) for row in rows
        ]),
        'p1_rank_mean': safe_mean([
            finite(row.get('p1_rank')) for row in rows
        ]),
        'p1_share': source_share(rows, 'p1'),
        'source_count_mean': safe_mean([
            finite(row.get('source_count')) for row in rows
        ]),
    }


def qrel_weight(doc_id: str, qrels: dict[str, float]) -> float:
    return max(float(qrels.get(doc_id, 0.0)), 0.0)


def qrel_weight_sum(docs: list[str], qrels: dict[str, float]) -> float:
    return sum(qrel_weight(doc_id, qrels) for doc_id in docs)


def positive_rank_shift(
    baseline_docs: list[str],
    candidate_docs: list[str],
    qrels: dict[str, float],
) -> float:
    baseline_rank = {
        doc_id: rank for rank, doc_id in enumerate(baseline_docs[:100], start=1)
    }
    candidate_rank = {
        doc_id: rank for rank, doc_id in enumerate(candidate_docs[:100], start=1)
    }
    shifts = []
    for doc_id in set(baseline_rank) & set(candidate_rank):
        if qrel_weight(doc_id, qrels) > 0.0:
            shifts.append(float(candidate_rank[doc_id] - baseline_rank[doc_id]))
    return mean(shifts)


def movement_stats(
    *,
    baseline_docs: list[str],
    baseline_row_map: dict[str, dict[str, Any]],
    candidate_docs: list[str],
    candidate_row_map: dict[str, dict[str, Any]],
    qrels: dict[str, float],
) -> dict[str, Any]:
    baseline_top100 = set(baseline_docs[:100])
    candidate_top100 = set(candidate_docs[:100])
    entrants = [
        doc_id for doc_id in candidate_docs[:100]
        if doc_id not in baseline_top100
    ]
    exits = [
        doc_id for doc_id in baseline_docs[:100]
        if doc_id not in candidate_top100
    ]
    entrant_qrels = [
        doc_id for doc_id in entrants
        if qrel_weight(doc_id, qrels) > 0.0
    ]
    exit_qrels = [
        doc_id for doc_id in exits
        if qrel_weight(doc_id, qrels) > 0.0
    ]
    return {
        'candidate_positive_top10_weight': qrel_weight_sum(
            candidate_docs[:10],
            qrels,
        ),
        'candidate_positive_top100_weight': qrel_weight_sum(
            candidate_docs[:100],
            qrels,
        ),
        'entrant_baseline_source': source_stats(entrants, baseline_row_map),
        'entrant_candidate_source': source_stats(entrants, candidate_row_map),
        'entrant_count': len(entrants),
        'entrant_positive_count': len(entrant_qrels),
        'entrant_positive_doc_ids': entrant_qrels[:10],
        'entrant_positive_weight': qrel_weight_sum(entrants, qrels),
        'exit_baseline_source': source_stats(exits, baseline_row_map),
        'exit_candidate_source': source_stats(exits, candidate_row_map),
        'exit_count': len(exits),
        'exit_positive_count': len(exit_qrels),
        'exit_positive_doc_ids': exit_qrels[:10],
        'exit_positive_weight': qrel_weight_sum(exits, qrels),
        'net_positive_top100_weight': (
            qrel_weight_sum(candidate_docs[:100], qrels)
            - qrel_weight_sum(baseline_docs[:100], qrels)
        ),
        'positive_rank_shift_mean': positive_rank_shift(
            baseline_docs,
            candidate_docs,
            qrels,
        ),
        'top100_overlap': top_overlap(baseline_docs, candidate_docs, 100),
        'top95_overlap': top_overlap(baseline_docs, candidate_docs, 95),
    }


def classify_mechanism(
    delta: dict[str, float],
    movement: dict[str, Any],
) -> str:
    if (
        movement['exit_positive_weight']
        > movement['entrant_positive_weight']
    ):
        if movement['entrant_baseline_source']['bm25_only_share'] >= 0.5:
            return 'positive_displaced_by_lexical_entrant'
        return 'positive_displacement'
    if (
        delta['map_at_100'] < 0.0
        or delta['ndcg_at_10'] < 0.0
        or delta['mrr_at_20'] < 0.0
    ):
        if movement['positive_rank_shift_mean'] > 0.0:
            return 'positive_rank_demoted'
        return 'rank_order_or_score_shape_harm'
    if delta['candidate_upper_bound'] < 0.0:
        return 'cub_harm_without_top100_positive_loss'
    if delta['recall_at_100'] > 0.0 or delta['map_at_100'] > 0.0:
        return 'useful_movement'
    return 'neutral_or_mixed'


def query_analysis(
    *,
    baseline_docs: list[str],
    baseline_metrics: dict[str, float],
    baseline_row_map: dict[str, dict[str, Any]],
    candidate_docs: list[str],
    candidate_metrics: dict[str, float],
    candidate_row_map: dict[str, dict[str, Any]],
    qrels: dict[str, float],
) -> dict[str, Any]:
    delta = metric_delta(baseline_metrics, candidate_metrics)
    movement = movement_stats(
        baseline_docs=baseline_docs,
        baseline_row_map=baseline_row_map,
        candidate_docs=candidate_docs,
        candidate_row_map=candidate_row_map,
        qrels=qrels,
    )
    return {
        'delta_vs_baseline': delta,
        'mechanism': classify_mechanism(delta, movement),
        'movement': movement,
    }


def example_lookup(
    examples: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    return {
        f'{example["dataset"]}:{example["query_id"]}': example
        for example in examples
    }


def weighted_summary(rows: list[dict[str, Any]], source: str) -> dict[str, float]:
    return summarize_query_rows([
        {
            'event_count': 0,
            'metrics': row['variants'][source]['metrics'],
            'query_id': f'{row["dataset"]}:{row["query_id"]}',
            'target_hit_at_100': 0.0,
        }
        for row in rows
    ])


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    baseline = weighted_summary(rows, 'baseline')
    sources = {}
    for source in ('aggressive', 'conservative', 'veto'):
        summary = weighted_summary(rows, source)
        sources[source] = {
            'delta_vs_baseline': metric_delta(baseline, summary),
            'summary': summary,
        }
    mechanism_counts = Counter([
        row['variants']['aggressive']['mechanism']
        for row in rows
    ])
    movement_means = {}
    for source in ('aggressive', 'conservative', 'veto'):
        movement_means[source] = {
            'entrant_count': mean([
                float(row['variants'][source]['movement']['entrant_count'])
                for row in rows
            ]),
            'entrant_positive_weight': mean([
                float(row['variants'][source]['movement'][
                    'entrant_positive_weight'
                ])
                for row in rows
            ]),
            'exit_positive_weight': mean([
                float(row['variants'][source]['movement'][
                    'exit_positive_weight'
                ])
                for row in rows
            ]),
            'net_positive_top100_weight': mean([
                float(row['variants'][source]['movement'][
                    'net_positive_top100_weight'
                ])
                for row in rows
            ]),
            'top95_overlap': mean([
                float(row['variants'][source]['movement']['top95_overlap'])
                for row in rows
            ]),
        }
    return {
        'bucket_counts': dict(Counter(row['bucket'] for row in rows)),
        'mechanism_counts': dict(mechanism_counts),
        'movement_means': movement_means,
        'query_count': len(rows),
        'sources': sources,
    }


def top_harm_examples(
    rows: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    def harm_score(row: dict[str, Any]) -> float:
        delta = row['variants']['aggressive']['delta_vs_baseline']
        return (
            min(delta['candidate_upper_bound'], 0.0) * 10.0
            + min(delta['map_at_100'], 0.0) * 5.0
            + min(delta['ndcg_at_10'], 0.0) * 5.0
            + min(delta['mrr_at_20'], 0.0) * 5.0
            + min(delta['recall_at_100'], 0.0) * 5.0
        )

    selected = sorted(rows, key=harm_score)[:limit]
    out = []
    for row in selected:
        aggr = row['variants']['aggressive']
        movement = aggr['movement']
        out.append({
            'bucket': row['bucket'],
            'delta_vs_baseline': aggr['delta_vs_baseline'],
            'exit_positive_doc_ids': movement['exit_positive_doc_ids'],
            'exit_positive_weight': movement['exit_positive_weight'],
            'harm_probability': row['harm_probability'],
            'mechanism': aggr['mechanism'],
            'query_id': row['query_id'],
            'threshold': row['threshold'],
            'veto': row['veto'],
        })
    return out


def build_query_row(
    *,
    example: dict[str, Any],
    prediction: dict[str, Any],
    baseline_docs: list[str],
    baseline_metrics: dict[str, float],
    baseline_rows: list[dict[str, Any]],
    aggressive_docs: list[str],
    aggressive_metrics: dict[str, float],
    aggressive_rows: list[dict[str, Any]],
    conservative_docs: list[str],
    conservative_metrics: dict[str, float],
    conservative_rows: list[dict[str, Any]],
    dataset: str,
    qrels: dict[str, float],
    query_id: str,
) -> dict[str, Any]:
    baseline_row_map = source_row_map(baseline_rows)
    aggressive_row_map = source_row_map(aggressive_rows)
    conservative_row_map = source_row_map(conservative_rows)
    veto = bool(prediction['veto'])
    veto_docs = conservative_docs if veto else aggressive_docs
    veto_metrics = conservative_metrics if veto else aggressive_metrics
    veto_row_map = conservative_row_map if veto else aggressive_row_map
    actual_harm = bool(harm_label(example, 'utility_or_cub'))
    bucket = (
        'tp' if veto and actual_harm else
        'fp' if veto and not actual_harm else
        'fn' if not veto and actual_harm else
        'tn'
    )
    variants = {
        'baseline': {
            'metrics': baseline_metrics,
        },
        'aggressive': {
            'metrics': aggressive_metrics,
            **query_analysis(
                baseline_docs=baseline_docs,
                baseline_metrics=baseline_metrics,
                baseline_row_map=baseline_row_map,
                candidate_docs=aggressive_docs,
                candidate_metrics=aggressive_metrics,
                candidate_row_map=aggressive_row_map,
                qrels=qrels,
            ),
        },
        'conservative': {
            'metrics': conservative_metrics,
            **query_analysis(
                baseline_docs=baseline_docs,
                baseline_metrics=baseline_metrics,
                baseline_row_map=baseline_row_map,
                candidate_docs=conservative_docs,
                candidate_metrics=conservative_metrics,
                candidate_row_map=conservative_row_map,
                qrels=qrels,
            ),
        },
        'veto': {
            'metrics': veto_metrics,
            **query_analysis(
                baseline_docs=baseline_docs,
                baseline_metrics=baseline_metrics,
                baseline_row_map=baseline_row_map,
                candidate_docs=veto_docs,
                candidate_metrics=veto_metrics,
                candidate_row_map=veto_row_map,
                qrels=qrels,
            ),
        },
    }
    return {
        'actual_harm': actual_harm,
        'bucket': bucket,
        'dataset': dataset,
        'harm_probability': float(prediction['harm_probability']),
        'query_id': query_id,
        'threshold': float(prediction['threshold']),
        'variants': variants,
        'veto': veto,
    }


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    examples_by_key: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    variants = built_in_variants()
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=list(variants.values()),
    )
    rows = []
    counters = Counter(prepared['counters'])
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    for query_id, context in prepared['contexts'].items():
        key = f'{dataset}:{query_id}'
        if key not in examples_by_key or key not in predictions:
            counters['missing_cached_example_or_prediction'] += 1
            continue
        baseline_rows = query_native_hybrid_feature_rows(
            conn,
            args=context['eval_args'],
            doc_ord_map_table=doc_ord_map_table,
            query=context['query'],
        )
        baseline_docs = context['baseline_docs']
        baseline_metrics = metrics_for_query(
            baseline_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        aggressive_docs, aggressive_rows, _ = docs_and_rows_for_variant(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            variant=variants['aggressive'],
        )
        conservative_docs, conservative_rows, _ = docs_and_rows_for_variant(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            variant=variants['conservative'],
        )
        if not aggressive_docs:
            aggressive_docs = baseline_docs
            aggressive_rows = baseline_rows
            counters['aggressive_missing_atoms'] += 1
        if not conservative_docs:
            conservative_docs = baseline_docs
            conservative_rows = baseline_rows
            counters['conservative_missing_atoms'] += 1
        aggressive_metrics = metrics_for_query(
            aggressive_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        conservative_metrics = metrics_for_query(
            conservative_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        rows.append(build_query_row(
            aggressive_docs=aggressive_docs,
            aggressive_metrics=aggressive_metrics,
            aggressive_rows=aggressive_rows,
            baseline_docs=baseline_docs,
            baseline_metrics=baseline_metrics,
            baseline_rows=baseline_rows,
            conservative_docs=conservative_docs,
            conservative_metrics=conservative_metrics,
            conservative_rows=conservative_rows,
            dataset=dataset,
            example=examples_by_key[key],
            prediction=predictions[key],
            qrels=context['qrels'],
            query_id=query_id,
        ))
    return {
        'counters': dict(counters),
        'dataset': dataset,
        'hard_examples': top_harm_examples(
            rows,
            limit=args.top_examples_per_dataset,
        ),
        'rows': rows,
        'summary': summarize_group(rows),
    }


def aggregate_payload(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    all_rows = [
        row for dataset_row in dataset_rows
        for row in dataset_row['rows']
    ]
    by_bucket = defaultdict(list)
    for row in all_rows:
        by_bucket[row['bucket']].append(row)
    return {
        'by_bucket': {
            bucket: summarize_group(rows)
            for bucket, rows in sorted(by_bucket.items())
        },
        'surface': summarize_group(all_rows),
    }


def fmt_delta(delta: dict[str, float]) -> str:
    return (
        f'{delta["recall_at_100"]:+.6f} | '
        f'{delta["map_at_100"]:+.6f} | '
        f'{delta["ndcg_at_10"]:+.6f} | '
        f'{delta["mrr_at_20"]:+.6f} | '
        f'{delta["candidate_upper_bound"]:+.6f}'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1197 Candidate Movement Audit',
        '',
        'M1197 inspects hard-row top100 movement for the current qrels-free',
        'BM25-top posting delta and M1191 veto.  It does not train or tune a',
        'new policy.',
        '',
        f'- Focus datasets: `{", ".join(payload["focus_datasets"])}`',
        f'- Query count: `{payload["aggregate"]["surface"]["query_count"]}`',
        f'- Input cache: `{payload["input_json"]}`',
        '',
        '## Focus Macro',
        '',
        '| Source | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in ('aggressive', 'conservative', 'veto'):
        delta = payload['aggregate']['surface']['sources'][source][
            'delta_vs_baseline'
        ]
        lines.append(f'| `{source}` | {fmt_delta(delta)} |')
    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| Dataset | Queries | Source | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset_row in payload['dataset_rows']:
        summary = dataset_row['summary']
        for source in ('aggressive', 'conservative', 'veto'):
            delta = summary['sources'][source]['delta_vs_baseline']
            lines.append(
                f'| `{dataset_row["dataset"]}` | '
                f'{summary["query_count"]} | `{source}` | '
                f'{fmt_delta(delta)} |'
            )
    lines.extend([
        '',
        '## Aggressive Mechanisms',
        '',
        '| Dataset | Mechanism counts | Bucket counts |',
        '| --- | --- | --- |',
    ])
    for dataset_row in payload['dataset_rows']:
        summary = dataset_row['summary']
        lines.append(
            f'| `{dataset_row["dataset"]}` | '
            f'`{json.dumps(summary["mechanism_counts"], sort_keys=True)}` | '
            f'`{json.dumps(summary["bucket_counts"], sort_keys=True)}` |'
        )
    lines.extend([
        '',
        '## Bucket Movement Means',
        '',
        '| Bucket | Queries | Source | Entrants | Exit positive | '
        'Entrant positive | Net positive | Top95 |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for bucket, summary in payload['aggregate']['by_bucket'].items():
        for source in ('aggressive', 'conservative', 'veto'):
            means = summary['movement_means'][source]
            lines.append(
                f'| `{bucket}` | {summary["query_count"]} | `{source}` | '
                f'{means["entrant_count"]:.3f} | '
                f'{means["exit_positive_weight"]:.6f} | '
                f'{means["entrant_positive_weight"]:.6f} | '
                f'{means["net_positive_top100_weight"]:.6f} | '
                f'{means["top95_overlap"]:.6f} |'
            )
    lines.extend([
        '',
        '## Hard Examples',
        '',
        '| Dataset | Query | Bucket | Veto | p(harm) | Mechanism | dRecall | '
        'dMAP | dNDCG | dMRR | dCUB | Exit positive |',
        '| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ])
    for dataset_row in payload['dataset_rows']:
        for row in dataset_row['hard_examples']:
            delta = row['delta_vs_baseline']
            lines.append(
                f'| `{dataset_row["dataset"]}` | `{row["query_id"]}` | '
                f'`{row["bucket"]}` | {int(row["veto"])} | '
                f'{row["harm_probability"]:.3f} | '
                f'`{row["mechanism"]}` | '
                f'{fmt_delta(delta)} | {row["exit_positive_weight"]:.6f} |'
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    mechanisms = Counter()
    for dataset_row in payload['dataset_rows']:
        mechanisms.update(dataset_row['summary']['mechanism_counts'])
    displacement = (
        mechanisms['positive_displacement']
        + mechanisms['positive_displaced_by_lexical_entrant']
    )
    rank_harm = (
        mechanisms['positive_rank_demoted']
        + mechanisms['rank_order_or_score_shape_harm']
    )
    if displacement > rank_harm:
        return (
            'Hard-row harm is dominated by relevant-document displacement.  '
            'The next iteration should add qrels-free displacement risk '
            'features or change the proposal so entrants cannot evict '
            'protected positives.'
        )
    if rank_harm > 0:
        return (
            'Hard-row harm is dominated by rank/order shifts rather than pure '
            'candidate loss.  The next iteration should model score-shape '
            'risk before admitting query-local posting deltas.'
        )
    return (
        'No dominant movement mechanism was isolated.  Do not expand this '
        'proposal family until observability improves.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    examples, feature_names = load_examples(args.input_json)
    examples_by_key = example_lookup(examples)
    prediction_payload = cv_predictions(
        examples,
        feature_names=feature_names,
        harm_mode=args.harm_mode,
        model_name=args.model,
    )
    predictions = prediction_payload['predictions']
    focus_datasets = parse_csv(args.focus_datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in focus_datasets:
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                examples_by_key=examples_by_key,
                predictions=predictions,
            ))
    aggregate = aggregate_payload(dataset_rows)
    output_json = args.output_json or (
        args.output_root / 'm1197_candidate_movement_audit.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1197_candidate_movement_audit.md'
    )
    payload = {
        'aggregate': aggregate,
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'focus_datasets': focus_datasets,
        'input_json': str(args.input_json),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'prediction_folds': prediction_payload['folds'],
        'schema': 'm1197_candidate_movement_audit_v1',
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'query_count': payload['aggregate']['surface']['query_count'],
        'surface_sources': payload['aggregate']['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
