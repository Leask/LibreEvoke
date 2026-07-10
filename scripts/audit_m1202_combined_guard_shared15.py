#!/usr/bin/env python3
"""M1202 combined guard for consensus atom proposal on shared15.

M1201 showed that a top1000 overlap guard is macro-positive but still has
row-level losses.  M1202 collects per-query qrels-free movement features and
tests combined guards:

* fixed rules that combine candidate-k and head stability;
* a leave-one-dataset-out logistic veto trained only on qrels-free features.

The output remains a unified posting behavior: either use the generated query
posting delta or keep the baseline P1 query.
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

import numpy as np
import psycopg
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1199_consensus_atom_proposal_smoke import context_variants
from audit_m1199_consensus_atom_proposal_smoke import docs_and_rows_for_atom_variant
from audit_m1199_consensus_atom_proposal_smoke import proposal_variants
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows
from audit_m676_generated_posting_delta_feasibility import top_overlap
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1202_combined_guard_shared15_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Combined qrels-free guard for consensus atom proposal.',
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
    parser.add_argument('--proposal-name', default='consensus2_mean_s0.10')
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--label-mode', default='contract_harm')
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def finite(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def safe_mean(values: list[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    return mean(clean) if clean else math.nan


def selected_variant(name: str) -> Any:
    for variant in proposal_variants():
        if variant.name == name:
            return variant
    raise ValueError(f'unknown proposal: {name}')


def source_row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['doc_id']): row for row in rows}


def source_stats(
    docs: list[str],
    row_map: dict[str, dict[str, Any]],
) -> dict[str, float]:
    rows = [row_map.get(doc_id, {}) for doc_id in docs]
    bm25_only = []
    dual = []
    source_counts = []
    bm25_ranks = []
    p1_ranks = []
    fused_ranks = []
    for row in rows:
        has_bm25 = row.get('bm25_rank') is not None
        has_p1 = row.get('p1_rank') is not None
        bm25_only.append(1.0 if has_bm25 and not has_p1 else 0.0)
        dual.append(1.0 if has_bm25 and has_p1 else 0.0)
        source_counts.append(finite(row.get('source_count')))
        bm25_ranks.append(finite(row.get('bm25_rank')))
        p1_ranks.append(finite(row.get('p1_rank')))
        fused_ranks.append(finite(row.get('fused_rank')))
    return {
        'bm25_only_share': mean(bm25_only) if rows else 0.0,
        'bm25_rank_mean': safe_mean(bm25_ranks),
        'dual_share': mean(dual) if rows else 0.0,
        'fused_rank_mean': safe_mean(fused_ranks),
        'p1_rank_mean': safe_mean(p1_ranks),
        'source_count_mean': safe_mean(source_counts),
    }


def qrels_free_features(
    *,
    baseline_docs: list[str],
    baseline_rows: list[dict[str, Any]],
    candidate_docs: list[str],
    candidate_rows: list[dict[str, Any]],
) -> dict[str, float]:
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
    baseline_map = source_row_map(baseline_rows)
    candidate_map = source_row_map(candidate_rows)
    features = {
        'changed_at_10': 1.0 - top_overlap(baseline_docs, candidate_docs, 10),
        'changed_at_20': 1.0 - top_overlap(baseline_docs, candidate_docs, 20),
        'changed_at_50': 1.0 - top_overlap(baseline_docs, candidate_docs, 50),
        'changed_at_95': 1.0 - top_overlap(baseline_docs, candidate_docs, 95),
        'changed_at_100': 1.0 - top_overlap(baseline_docs, candidate_docs, 100),
        'changed_at_1000': (
            1.0 - top_overlap(baseline_docs, candidate_docs, 1000)
        ),
        'entrant_count': float(len(entrants)),
        'exit_count': float(len(exits)),
        'top10_overlap': top_overlap(baseline_docs, candidate_docs, 10),
        'top20_overlap': top_overlap(baseline_docs, candidate_docs, 20),
        'top50_overlap': top_overlap(baseline_docs, candidate_docs, 50),
        'top95_overlap': top_overlap(baseline_docs, candidate_docs, 95),
        'top100_overlap': top_overlap(baseline_docs, candidate_docs, 100),
        'top1000_overlap': top_overlap(baseline_docs, candidate_docs, 1000),
    }
    for prefix, docs, row_map in (
        ('entrant_baseline', entrants, baseline_map),
        ('entrant_candidate', entrants, candidate_map),
        ('exit_baseline', exits, baseline_map),
        ('exit_candidate', exits, candidate_map),
    ):
        for key, value in source_stats(docs, row_map).items():
            features[f'{prefix}_{key}'] = value
    return features


def metric_harm(delta: dict[str, float], mode: str) -> int:
    if mode == 'contract_harm':
        return int(any(float(delta[key]) < 0.0 for key in METRIC_KEYS))
    if mode == 'rank_or_cub_harm':
        keys = ('candidate_upper_bound', 'map_at_100', 'mrr_at_20',
                'ndcg_at_10')
        return int(any(float(delta[key]) < 0.0 for key in keys))
    raise ValueError(f'unknown label mode: {mode}')


def query_record(
    *,
    baseline_docs: list[str],
    baseline_metrics: dict[str, float],
    baseline_rows: list[dict[str, Any]],
    candidate_docs: list[str],
    candidate_metrics: dict[str, float],
    candidate_rows: list[dict[str, Any]],
    dataset: str,
    label_mode: str,
    query_id: str,
) -> dict[str, Any]:
    delta = metric_delta(baseline_metrics, candidate_metrics)
    return {
        'baseline_metrics': baseline_metrics,
        'candidate_metrics': candidate_metrics,
        'dataset': dataset,
        'delta_vs_baseline': delta,
        'features': qrels_free_features(
            baseline_docs=baseline_docs,
            baseline_rows=baseline_rows,
            candidate_docs=candidate_docs,
            candidate_rows=candidate_rows,
        ),
        'harm_label': metric_harm(delta, label_mode),
        'query_id': query_id,
    }


def collect_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
) -> dict[str, Any]:
    variant = selected_variant(args.proposal_name)
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=context_variants(),
    )
    records = []
    counters = Counter(prepared['counters'])
    for query_id, context in prepared['contexts'].items():
        baseline_rows = query_native_hybrid_feature_rows(
            conn,
            args=context['eval_args'],
            doc_ord_map_table=prepared['doc_ord_map_table'],
            query=context['query'],
        )
        baseline_docs = context['baseline_docs']
        baseline_metrics = metrics_for_query(
            baseline_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        candidate_docs, candidate_rows, _query = docs_and_rows_for_atom_variant(
            conn,
            args=args,
            context=context,
            doc_atoms=prepared['doc_atoms'],
            doc_ord_map_table=prepared['doc_ord_map_table'],
            variant=variant,
        )
        if not candidate_docs:
            counters['candidate_missing_atoms'] += 1
            candidate_docs = baseline_docs
            candidate_rows = baseline_rows
        candidate_metrics = metrics_for_query(
            candidate_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        records.append(query_record(
            baseline_docs=baseline_docs,
            baseline_metrics=baseline_metrics,
            baseline_rows=baseline_rows,
            candidate_docs=candidate_docs,
            candidate_metrics=candidate_metrics,
            candidate_rows=candidate_rows,
            dataset=dataset,
            label_mode=args.label_mode,
            query_id=query_id,
        ))
    return {
        'counters': dict(counters),
        'dataset': dataset,
        'records': records,
    }


def feature_names(records: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name for record in records
        for name in record['features']
    })


def feature_matrix(
    records: list[dict[str, Any]],
    names: list[str],
) -> np.ndarray:
    return np.array([
        [finite(record['features'].get(name)) for name in names]
        for record in records
    ], dtype=np.float64)


def make_model() -> Any:
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=1202,
        ),
    )


def query_rows_for_source(
    records: list[dict[str, Any]],
    *,
    probabilities: dict[str, float] | None = None,
    source: str,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        key = f'{record["dataset"]}:{record["query_id"]}'
        if source == 'baseline':
            metrics = record['baseline_metrics']
            take = 0.0
        elif source == 'proposal':
            metrics = record['candidate_metrics']
            take = 1.0
        elif source == 'rule_o1000_099':
            take_proposal = record['features']['top1000_overlap'] >= 0.99
            metrics = (
                record['candidate_metrics'] if take_proposal
                else record['baseline_metrics']
            )
            take = 1.0 if take_proposal else 0.0
        elif source == 'rule_o1000_099_head095':
            take_proposal = (
                record['features']['top1000_overlap'] >= 0.99
                and record['features']['top95_overlap'] >= 0.99
            )
            metrics = (
                record['candidate_metrics'] if take_proposal
                else record['baseline_metrics']
            )
            take = 1.0 if take_proposal else 0.0
        elif source == 'model_veto':
            if probabilities is None:
                raise ValueError('model_veto requires probabilities')
            veto = float(probabilities[key]) >= threshold
            metrics = (
                record['baseline_metrics'] if veto
                else record['candidate_metrics']
            )
            take = 0.0 if veto else 1.0
        elif source == 'model_or_o1000_099':
            if probabilities is None:
                raise ValueError('model_or_o1000_099 requires probabilities')
            veto = (
                float(probabilities[key]) >= threshold
                or record['features']['top1000_overlap'] < 0.99
            )
            metrics = (
                record['baseline_metrics'] if veto
                else record['candidate_metrics']
            )
            take = 0.0 if veto else 1.0
        else:
            raise ValueError(f'unknown source: {source}')
        rows.append({
            'event_count': 0,
            'gate_take': take,
            'metrics': metrics,
            'query_id': key,
            'target_hit_at_100': 0.0,
        })
    return rows


def summarize_source(
    records: list[dict[str, Any]],
    *,
    probabilities: dict[str, float] | None = None,
    source: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    rows = query_rows_for_source(
        records,
        probabilities=probabilities,
        source=source,
        threshold=threshold,
    )
    summary = summarize_query_rows(rows)
    summary['gate_take_rate'] = mean([float(row['gate_take']) for row in rows])
    return summary


def score_delta(delta: dict[str, float]) -> float:
    score = (
        5.0 * delta['recall_at_100']
        + 4.0 * delta['map_at_100']
        + 3.0 * delta['ndcg_at_10']
        + 3.0 * delta['mrr_at_20']
        + 2.0 * delta['candidate_upper_bound']
    )
    for key in METRIC_KEYS:
        if delta[key] < 0.0:
            score -= 18.0 * abs(delta[key])
    return score


def select_threshold(
    records: list[dict[str, Any]],
    probabilities: dict[str, float],
    *,
    source: str,
) -> tuple[float, dict[str, Any]]:
    baseline = summarize_source(records, source='baseline')
    best = {
        'delta_vs_baseline': None,
        'score': -1.0e18,
        'summary': None,
        'threshold': 0.5,
    }
    for threshold in np.linspace(0.05, 0.95, 19):
        summary = summarize_source(
            records,
            probabilities=probabilities,
            source=source,
            threshold=float(threshold),
        )
        delta = metric_delta(baseline, summary)
        score = score_delta(delta)
        if score > best['score']:
            best = {
                'delta_vs_baseline': delta,
                'score': score,
                'summary': summary,
                'threshold': float(threshold),
            }
    return float(best['threshold']), best


def cross_validated_model(
    records: list[dict[str, Any]],
    names: list[str],
) -> dict[str, Any]:
    datasets = sorted({record['dataset'] for record in records})
    probabilities: dict[str, float] = {}
    folds = []
    for heldout in datasets:
        train = [record for record in records if record['dataset'] != heldout]
        test = [record for record in records if record['dataset'] == heldout]
        y_train = np.array([
            int(record['harm_label']) for record in train
        ], dtype=np.int64)
        if len(set(y_train.tolist())) < 2:
            threshold = 1.0
            test_prob = np.zeros(len(test), dtype=np.float64)
            selection = {'reason': 'single_class'}
        else:
            model = make_model()
            model.fit(feature_matrix(train, names), y_train)
            train_prob_values = model.predict_proba(
                feature_matrix(train, names),
            )[:, 1]
            train_prob = {
                f'{record["dataset"]}:{record["query_id"]}': float(prob)
                for record, prob in zip(train, train_prob_values, strict=True)
            }
            threshold, selection = select_threshold(
                train,
                train_prob,
                source='model_veto',
            )
            test_prob = model.predict_proba(feature_matrix(test, names))[:, 1]
        for record, prob in zip(test, test_prob, strict=True):
            probabilities[f'{record["dataset"]}:{record["query_id"]}'] = (
                float(prob)
            )
        folds.append({
            'heldout_dataset': heldout,
            'label_rate_train': float(np.mean(y_train)) if len(y_train) else 0.0,
            'query_count': len(test),
            'selected_threshold': threshold,
            'train_selection': selection,
        })
    return {
        'folds': folds,
        'probabilities': probabilities,
    }


def aggregate(
    records: list[dict[str, Any]],
    *,
    probabilities: dict[str, float],
) -> dict[str, Any]:
    baseline = summarize_source(records, source='baseline')
    sources = {}
    for source in (
        'proposal',
        'rule_o1000_099',
        'rule_o1000_099_head095',
        'model_veto',
        'model_or_o1000_099',
    ):
        kwargs = {}
        if source in ('model_veto', 'model_or_o1000_099'):
            kwargs = {'probabilities': probabilities}
        summary = summarize_source(records, source=source, **kwargs)
        delta = metric_delta(baseline, summary)
        sources[source] = {
            'delta_vs_baseline': delta,
            'negative_metric_count': sum(
                1 for value in delta.values() if value < -1.0e-12
            ),
            'score': score_delta(delta),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'sources': sources,
    }


def per_dataset(
    records: list[dict[str, Any]],
    *,
    probabilities: dict[str, float],
) -> list[dict[str, Any]]:
    out = []
    for dataset in sorted({record['dataset'] for record in records}):
        subset = [record for record in records if record['dataset'] == dataset]
        out.append({
            'dataset': dataset,
            'query_count': len(subset),
            'surface': aggregate(subset, probabilities=probabilities),
        })
    return out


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
        '# M1202 Combined Guard Shared15',
        '',
        'M1202 tests fixed and learned qrels-free combined guards for the',
        'M1201 consensus atom proposal.  The action is still native unified',
        'posting behavior: apply the query-local atom delta or keep baseline.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        f'- Feature count: `{payload["feature_count"]}`',
        f'- Label mode: `{payload["label_mode"]}`',
        '',
        '## Macro',
        '',
        '| Source | Take | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(
        payload['surface']['sources'].items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    ):
        summary = row['summary']
        lines.append(
            f'| `{name}` | {summary["gate_take_rate"]:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | {row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Per Dataset Negative Metric Counts',
        '',
        '| Dataset | Source | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset_row in payload['dataset_rows']:
        for source, row in dataset_row['surface']['sources'].items():
            lines.append(
                f'| `{dataset_row["dataset"]}` | `{source}` | '
                f'{row["negative_metric_count"]} | '
                f'{fmt_delta(row["delta_vs_baseline"])} |'
            )
    lines.extend([
        '',
        '## Fold Thresholds',
        '',
        '| Heldout | Queries | Train label rate | Threshold | Train score |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for fold in payload['folds']:
        selection = fold['train_selection']
        lines.append(
            f'| `{fold["heldout_dataset"]}` | {fold["query_count"]} | '
            f'{fold["label_rate_train"]:.3f} | '
            f'{fold["selected_threshold"]:.3f} | '
            f'{selection.get("score", 0.0):.6f} |'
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
    fixed = sources['rule_o1000_099']
    learned = sources['model_veto']
    learned_delta = learned['delta_vs_baseline']
    fixed_delta = fixed['delta_vs_baseline']
    learned_non_negative = learned['negative_metric_count'] == 0
    learned_safer = (
        learned_delta['candidate_upper_bound']
        >= fixed_delta['candidate_upper_bound']
        and learned_delta['mrr_at_20'] >= fixed_delta['mrr_at_20']
        and learned_delta['ndcg_at_10'] >= fixed_delta['ndcg_at_10']
    )
    if learned_non_negative and learned_safer:
        return (
            '`model_veto` is a retained learned safety signal: it keeps all '
            'macro deltas non-negative and improves CUB/MRR/NDCG versus the '
            'fixed `rule_o1000_099` guard, while giving back some '
            'Recall/MAP.  Keep M1201 as the fixed baseline, but carry '
            '`model_veto` forward as a Pareto-adjacent safety candidate.'
        )
    return (
        'The learned combined guard does not improve the M1201 fixed '
        '`rule_o1000_099` safety frontier.  Keep M1201 as the fixed baseline '
        'and move to proposal source redesign rather than another guard pass.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(collect_dataset(
                conn,
                args=args,
                dataset=dataset,
            ))
    records = [
        record for dataset_row in dataset_rows
        for record in dataset_row['records']
    ]
    names = feature_names(records)
    cv = cross_validated_model(records, names)
    surface = aggregate(records, probabilities=cv['probabilities'])
    output_json = args.output_json or (
        args.output_root / 'm1202_combined_guard_shared15.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1202_combined_guard_shared15.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'dataset_rows': per_dataset(
            records,
            probabilities=cv['probabilities'],
        ),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'feature_count': len(names),
        'feature_names': names,
        'folds': cv['folds'],
        'label_mode': args.label_mode,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'proposal_name': args.proposal_name,
        'schema': 'm1202_combined_guard_shared15_v1',
        'surface': surface,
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
        'surface': payload['surface'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
