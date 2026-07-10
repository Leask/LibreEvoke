#!/usr/bin/env python3
"""M1207 row-local observability damage-veto audit.

M1191 showed that damage-veto control works better than accept-gating, but
M1195/M1196 showed that current features miss moderate-risk harmful queries.
M1207 keeps the same top3-vs-top1 action space and the same M1191 veto
contract, but recollects native rows to add row-local movement features:
entrant/exit score margins, boundary score shifts, and top100 source changes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1187_context_candidate_delta_replay import ContextVariant
from audit_m1190_qrels_free_risk_feature_gate import build_features
from audit_m1190_qrels_free_risk_feature_gate import docs_and_rows_for_variant
from audit_m1190_qrels_free_risk_feature_gate import feature_names
from audit_m1190_qrels_free_risk_feature_gate import metric_utility
from audit_m1191_damage_veto_gate import cross_validated_veto
from audit_m1191_damage_veto_gate import parse_csv
from audit_m1191_damage_veto_gate import summarize_source
from audit_m676_generated_posting_delta_feasibility import DeltaVariant
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1207_row_local_observability_veto_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Damage-veto with row-local movement features.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--harm-modes',
                        default='utility_or_cub,rank_metric,any_metric')
    parser.add_argument('--models', default='logistic')
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--aggressive-scale', type=float, default=0.10)
    parser.add_argument('--conservative-scale', type=float, default=0.10)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def policy_variants(args: argparse.Namespace) -> dict[str, ContextVariant]:
    return {
        'aggressive': ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=args.aggressive_scale,
                name=f'append8_s{args.aggressive_scale:.3f}_shared1',
                shared_boost=1.0,
            ),
            name=f'bm25_top_docs3_append8_s{args.aggressive_scale:.3f}',
            proposal_doc_count=3,
            proposal_source='bm25_top',
        ),
        'conservative': ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=args.conservative_scale,
                name=f'append8_s{args.conservative_scale:.3f}_shared1',
                shared_boost=1.0,
            ),
            name=f'bm25_top_docs1_append8_s{args.conservative_scale:.3f}',
            proposal_doc_count=1,
            proposal_source='bm25_top',
        ),
    }


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def numeric(values: list[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def mean(values: list[float]) -> float:
    values = numeric(values)
    return sum(values) / len(values) if values else math.nan


def minimum(values: list[float]) -> float:
    values = numeric(values)
    return min(values) if values else math.nan


def maximum(values: list[float]) -> float:
    values = numeric(values)
    return max(values) if values else math.nan


def row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['doc_id']): row for row in rows}


def rows_for_docs(
    docs: list[str],
    mapping: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [mapping[doc_id] for doc_id in docs if doc_id in mapping]


def share(rows: list[dict[str, Any]], predicate: Any) -> float:
    if not rows:
        return math.nan
    return sum(1.0 for row in rows if predicate(row)) / len(rows)


def row_stats(prefix: str, rows: list[dict[str, Any]]) -> dict[str, float]:
    fused = [finite(row.get('fused_score')) for row in rows]
    p1 = [finite(row.get('p1_score')) for row in rows]
    bm25 = [finite(row.get('bm25_score')) for row in rows]
    fused_rank = [finite(row.get('fused_rank')) for row in rows]
    return {
        f'{prefix}_bm25_only_share': share(
            rows,
            lambda row: row.get('bm25_rank') is not None
            and row.get('p1_rank') is None,
        ),
        f'{prefix}_bm25_score_mean': mean(bm25),
        f'{prefix}_count': float(len(rows)),
        f'{prefix}_dual_share': share(
            rows,
            lambda row: row.get('bm25_rank') is not None
            and row.get('p1_rank') is not None,
        ),
        f'{prefix}_fused_rank_mean': mean(fused_rank),
        f'{prefix}_fused_score_max': maximum(fused),
        f'{prefix}_fused_score_mean': mean(fused),
        f'{prefix}_fused_score_min': minimum(fused),
        f'{prefix}_p1_only_share': share(
            rows,
            lambda row: row.get('bm25_rank') is None
            and row.get('p1_rank') is not None,
        ),
        f'{prefix}_p1_score_mean': mean(p1),
        f'{prefix}_source_count_mean': mean([
            finite(row.get('source_count')) for row in rows
        ]),
    }


def boundary_score(
    docs: list[str],
    mapping: dict[str, dict[str, Any]],
    *,
    k: int,
) -> float:
    if len(docs) < k:
        return math.nan
    row = mapping.get(docs[k - 1])
    return finite(row.get('fused_score')) if row else math.nan


def diff(left: float, right: float) -> float:
    if not math.isfinite(left) or not math.isfinite(right):
        return math.nan
    return left - right


def movement_features(
    *,
    aggressive_docs: list[str],
    aggressive_rows: list[dict[str, Any]],
    baseline_docs: list[str],
    baseline_rows: list[dict[str, Any]],
    conservative_docs: list[str],
    conservative_rows: list[dict[str, Any]],
) -> dict[str, float]:
    base_map = row_map(baseline_rows)
    aggr_map = row_map(aggressive_rows)
    cons_map = row_map(conservative_rows)
    base100 = set(baseline_docs[:100])
    aggr100 = set(aggressive_docs[:100])
    cons100 = set(conservative_docs[:100])
    aggr_entrants = [doc for doc in aggressive_docs[:100] if doc not in base100]
    aggr_exits = [doc for doc in baseline_docs[:100] if doc not in aggr100]
    cons_entrants = [doc for doc in conservative_docs[:100] if doc not in base100]
    cons_exits = [doc for doc in baseline_docs[:100] if doc not in cons100]
    aggr_entrant_rows = rows_for_docs(aggr_entrants, aggr_map)
    aggr_exit_base_rows = rows_for_docs(aggr_exits, base_map)
    aggr_exit_aggr_rows = rows_for_docs(aggr_exits, aggr_map)
    cons_entrant_rows = rows_for_docs(cons_entrants, cons_map)
    cons_exit_base_rows = rows_for_docs(cons_exits, base_map)
    base_boundary = boundary_score(baseline_docs, base_map, k=100)
    aggr_boundary = boundary_score(aggressive_docs, aggr_map, k=100)
    cons_boundary = boundary_score(conservative_docs, cons_map, k=100)
    features = {
        'aggr_boundary100_minus_base': diff(aggr_boundary, base_boundary),
        'aggr_boundary100_minus_cons': diff(aggr_boundary, cons_boundary),
        'aggr_entrant_exit_count_delta': (
            float(len(aggr_entrants) - len(aggr_exits))
        ),
        'aggr_entrant_minus_exit_base_score': diff(
            mean([finite(row.get('fused_score')) for row in aggr_entrant_rows]),
            mean([finite(row.get('fused_score')) for row in aggr_exit_base_rows]),
        ),
        'aggr_entrant_min_minus_exit_max_base_score': diff(
            minimum([finite(row.get('fused_score')) for row in aggr_entrant_rows]),
            maximum([finite(row.get('fused_score')) for row in aggr_exit_base_rows]),
        ),
        'aggr_exit_rank_worsen_mean': mean([
            diff(
                finite(aggr_map.get(doc, {}).get('fused_rank')),
                finite(base_map.get(doc, {}).get('fused_rank')),
            )
            for doc in aggr_exits
        ]),
        'cons_boundary100_minus_base': diff(cons_boundary, base_boundary),
        'cons_entrant_exit_count_delta': (
            float(len(cons_entrants) - len(cons_exits))
        ),
        'cons_entrant_minus_exit_base_score': diff(
            mean([finite(row.get('fused_score')) for row in cons_entrant_rows]),
            mean([finite(row.get('fused_score')) for row in cons_exit_base_rows]),
        ),
    }
    features.update(row_stats('aggr_entrant', aggr_entrant_rows))
    features.update(row_stats('aggr_exit_base', aggr_exit_base_rows))
    features.update(row_stats('aggr_exit_aggr', aggr_exit_aggr_rows))
    features.update(row_stats('cons_entrant', cons_entrant_rows))
    features.update(row_stats('cons_exit_base', cons_exit_base_rows))
    return features


def collect_dataset_examples(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    variants: dict[str, Any],
) -> dict[str, Any]:
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=list(variants.values()),
    )
    examples = []
    counters = Counter(prepared['counters'])
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    for query_id, context in prepared['contexts'].items():
        baseline_docs = context['baseline_docs']
        qrels = context['qrels']
        baseline_rows = query_native_hybrid_feature_rows(
            conn,
            args=context['eval_args'],
            doc_ord_map_table=doc_ord_map_table,
            query=context['query'],
        )
        baseline_metrics = metrics_for_query(
            baseline_docs,
            qrels,
            candidate_k=args.candidate_k,
        )
        aggressive_docs, aggressive_rows, aggressive_query = docs_and_rows_for_variant(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            variant=variants['aggressive'],
        )
        conservative_docs, conservative_rows, _query = docs_and_rows_for_variant(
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
            qrels,
            candidate_k=args.candidate_k,
        )
        conservative_metrics = metrics_for_query(
            conservative_docs,
            qrels,
            candidate_k=args.candidate_k,
        )
        features = build_features(
            aggressive_docs=aggressive_docs,
            aggressive_rows=aggressive_rows,
            aggressive_query=aggressive_query,
            baseline_docs=baseline_docs,
            baseline_rows=baseline_rows,
            conservative_docs=conservative_docs,
            context=context,
            doc_atoms=doc_atoms,
            variants=variants,
        )
        features.update(movement_features(
            aggressive_docs=aggressive_docs,
            aggressive_rows=aggressive_rows,
            baseline_docs=baseline_docs,
            baseline_rows=baseline_rows,
            conservative_docs=conservative_docs,
            conservative_rows=conservative_rows,
        ))
        examples.append({
            'aggressive_metrics': aggressive_metrics,
            'baseline_metrics': baseline_metrics,
            'conservative_metrics': conservative_metrics,
            'dataset': dataset,
            'features': features,
            'query_id': query_id,
            'top95_overlap': features['aggressive_overlap_at_95'],
            'utility_aggressive': metric_utility(aggressive_metrics),
            'utility_baseline': metric_utility(baseline_metrics),
            'utility_conservative': metric_utility(conservative_metrics),
        })
    return {
        'counters': dict(counters),
        'dataset': dataset,
        'examples': examples,
    }


def score_delta(values: dict[str, float]) -> float:
    score = (
        5.0 * values['recall_at_100']
        + 3.0 * values['map_at_100']
        + 2.0 * values['ndcg_at_10']
        + 2.0 * values['mrr_at_20']
        + values['candidate_upper_bound']
    )
    if values['candidate_upper_bound'] < 0.0:
        score -= 25.0 * abs(values['candidate_upper_bound'])
    for key in ('map_at_100', 'ndcg_at_10', 'mrr_at_20'):
        if values[key] < 0.0:
            score -= 10.0 * abs(values[key])
    return score


def source_row(
    *,
    baseline: dict[str, Any],
    name: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    values = metric_delta(baseline, summary)
    return {
        'delta_vs_baseline': values,
        'negative_metric_count': sum(1 for value in values.values() if value < 0.0),
        'score': score_delta(values),
        'summary': summary,
        'variant': name,
    }


def fmt_delta(values: dict[str, float]) -> str:
    return (
        f'{values["recall_at_100"]:+.6f} | '
        f'{values["map_at_100"]:+.6f} | '
        f'{values["ndcg_at_10"]:+.6f} | '
        f'{values["mrr_at_20"]:+.6f} | '
        f'{values["candidate_upper_bound"]:+.6f}'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1207 Row-Local Observability Veto',
        '',
        'M1207 keeps the M1191 damage-veto contract and adds row-local',
        'movement features from native baseline/top3/top1 rows.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        f'- Feature count: `{payload["feature_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Take | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            f'| `{row["variant"]}` | '
            f'{row["summary"].get("gate_take_rate", 0.0):.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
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
    sources = payload['surface']['sources']
    best_veto = max(
        (row for name, row in sources.items() if name.startswith('veto_')),
        key=lambda row: row['score'],
    )
    aggressive = sources['aggressive']
    if (
        best_veto['negative_metric_count'] == 0
        and best_veto['score'] > aggressive['score']
    ):
        return (
            'Row-local observability improves the fixed aggressive frontier. '
            'Promote this veto to a broader/native replay candidate.'
        )
    if best_veto['negative_metric_count'] == 0:
        return (
            'Row-local observability keeps the damage-veto contract safe, but '
            'does not beat the existing M1191 frontier enough to scale.  The '
            'next step needs new supervision or proposal structure.'
        )
    return (
        'Row-local observability does not make the learned veto safe.  Treat '
        'the current feature family as capped and stop classifier tuning.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    variants = policy_variants(args)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(collect_dataset_examples(
                conn,
                args=args,
                dataset=dataset,
                variants=variants,
            ))
    examples = [
        example
        for dataset_row in dataset_rows
        for example in dataset_row['examples']
    ]
    names = feature_names(examples)
    baseline = summarize_source(examples, source='baseline')
    sources = {
        source: source_row(
            baseline=baseline,
            name=source,
            summary=summarize_source(examples, source=source),
        )
        for source in ('aggressive', 'conservative', 'oracle_pair')
    }
    for harm_mode in parse_csv(args.harm_modes):
        for model_name in parse_csv(args.models):
            cv = cross_validated_veto(
                examples,
                feature_names=names,
                harm_mode=harm_mode,
                model_name=model_name,
            )
            name = f'veto_{harm_mode}_{model_name}'
            sources[name] = source_row(
                baseline=baseline,
                name=name,
                summary=cv['summary'],
            )
            sources[name]['folds'] = cv['folds']
    output_json = args.output_json or (
        args.output_root / 'm1207_row_local_observability_veto.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1207_row_local_observability_veto.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(names),
        'feature_names': names,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1207_row_local_observability_veto_v1',
        'variant_config': {
            'aggressive_scale': args.aggressive_scale,
            'conservative_scale': args.conservative_scale,
        },
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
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
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
