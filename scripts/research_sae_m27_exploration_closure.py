#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from research_sae_common import tokenize, write_json
from research_sae_milestone2_deep_fusion import (
    QueryAtoms,
    Ranking,
    Rankings,
    base_query_atoms,
    evaluate_run,
)
from research_sae_milestone2_followup_experiments import format_float
from research_sae_milestone4_evidence_payload import (
    EvidencePayload,
    build_rows_for_dataset,
    limit_bundle_queries,
)
from research_sae_m26_dynamic_budget_sim import (
    DEFAULT_DATASETS,
    DEFAULT_DATA_ROOT,
    build_payload_grid,
    clip_query_atoms,
    predicted_postings,
    query_entropy,
    top_mass_ratio,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m27/exploration-closure'
DEFAULT_STABLE_ROOT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm27-exploration-closure'
)
DEFAULT_REPORT_PATH = REPO_ROOT / 'sae-m27-exploration-closure-report.md'
TEXT_ATOM_ROOT = REPO_ROOT / 'results/sae/text-atoms'
M24_SUMMARY = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm24-16384-distillation/summary.json'
)
M26_SUMMARY = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm26-dynamic-budget-full15/m26_dynamic_budget_sim.json'
)
M22_SUMMARY = (
    REPO_ROOT / 'results/sae/m22/concept-roadmap-exploration/m22_exploration.json'
)

METRIC_KEYS = [
    'recall@100',
    'mrr@20',
    'ndcg@10',
    'map@100',
]
INTERNAL_METRIC_KEYS = [
    'recall_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'map_at_100',
]


@dataclass(frozen=True)
class SelectorRule:
    name: str
    predicate: Callable[[dict[str, float]], bool]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run the M27 exploration closure harness. This is a model-side '
            'decision runner, not SQL/API productization.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='shared_sae_8192_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--stable-root', type=Path, default=DEFAULT_STABLE_ROOT)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument(
        '--skip-soft-selector',
        action='store_true',
        help='Only render closure from existing artifacts.',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def safe_metric(row: dict[str, Any], key: str) -> float:
    return float(row.get(key) or row.get(key.replace('@', '_at_')) or 0.0)


def ranking_score(row: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        safe_metric(row, 'ndcg@10'),
        safe_metric(row, 'map@100'),
        safe_metric(row, 'mrr@20'),
        safe_metric(row, 'recall@100'),
    )


def canonical_quality(row: dict[str, Any]) -> dict[str, float]:
    return {
        key: safe_metric(row, key)
        for key in METRIC_KEYS
    }


def full15_matrix(path: Path, payload: dict[str, Any]) -> bool:
    datasets = payload.get('datasets')
    if isinstance(datasets, list) and len(datasets) >= 15:
        return True
    if 'full15' in str(path):
        return True
    return False


def iter_text_student_rows(root: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(root.rglob('text_atom_training_matrix.json')):
        try:
            payload = load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not full15_matrix(path, payload):
            continue
        means = payload.get('means') or {}
        for source, metrics in means.items():
            if not str(source).startswith('bm25_student_atoms'):
                continue
            yield {
                'path': str(path),
                'source': str(source),
                'quality': canonical_quality(metrics),
                'datasets': len(payload.get('datasets') or []),
            }

    for path in sorted(root.rglob('checkpoint_eval_matrix.json')):
        try:
            payload = load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not full15_matrix(path, payload):
            continue
        for run_name, result in (payload.get('runs') or {}).items():
            means = result.get('means') or {}
            for source, metrics in means.items():
                if not str(source).startswith('bm25_student_atoms'):
                    continue
                yield {
                    'path': str(path),
                    'source': f'{run_name}:{source}',
                    'quality': canonical_quality(metrics),
                    'datasets': len(payload.get('datasets') or []),
                }


def teacher_gap(
    *,
    row: dict[str, float],
    teacher: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(teacher[key]) - float(row[key])
        for key in METRIC_KEYS
    }


def text_gate_decision(gap: dict[str, float]) -> str:
    strong = (
        gap['recall@100'] <= 0.005
        and gap['mrr@20'] <= 0.010
        and gap['ndcg@10'] <= 0.015
        and gap['map@100'] <= 0.015
    )
    product = (
        gap['recall@100'] <= 0.010
        and gap['mrr@20'] <= 0.015
        and gap['ndcg@10'] <= 0.025
        and gap['map@100'] <= 0.025
    )
    if strong:
        return 'strong-pass'
    if product:
        return 'product-research-pass'
    return 'fail'


def summarize_text_to_atoms() -> dict[str, Any]:
    summary = load_json(M24_SUMMARY)
    teacher = canonical_quality(summary['teachers']['shared_sae_16384_64']['quality'])
    baseline = canonical_quality(summary['references']['baseline_budget16']['quality'])
    rows = list(iter_text_student_rows(TEXT_ATOM_ROOT))
    if not rows:
        raise RuntimeError(f'no full15 text-student matrices under {TEXT_ATOM_ROOT}')
    best = max(rows, key=lambda item: ranking_score(item['quality']))
    baseline_gap = teacher_gap(row=baseline, teacher=teacher)
    best_gap = teacher_gap(row=best['quality'], teacher=teacher)
    return {
        'teacher_16384': teacher,
        'baseline_budget16': baseline,
        'baseline_gap': baseline_gap,
        'baseline_gate': text_gate_decision(baseline_gap),
        'best_existing_student': best,
        'best_existing_gap': best_gap,
        'best_existing_gate': text_gate_decision(best_gap),
        'scanned_full15_rows': len(rows),
        'decision': (
            'promoted'
            if text_gate_decision(best_gap) != 'fail'
            else 'open-final-push-failed'
        ),
    }


def query_metrics(
    *,
    query_id: str,
    ranking: Ranking,
    qrels: dict[str, dict[str, float]],
) -> dict[str, float]:
    relevant = {
        doc_id: float(weight)
        for doc_id, weight in qrels.get(query_id, {}).items()
        if float(weight) > 0.0
    }
    if not relevant:
        return {
            'recall_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'map_at_100': 0.0,
        }

    doc_ids = [doc_id for doc_id, _score in ranking]
    rel_set = set(relevant)
    hits100 = [doc_id for doc_id in doc_ids[:100] if doc_id in rel_set]
    recall = len(hits100) / max(1, len(rel_set))

    mrr = 0.0
    for rank, doc_id in enumerate(doc_ids[:20], start=1):
        if doc_id in rel_set:
            mrr = 1.0 / rank
            break

    dcg = 0.0
    for rank, doc_id in enumerate(doc_ids[:10], start=1):
        gain = relevant.get(doc_id, 0.0)
        if gain > 0.0:
            dcg += gain / math.log2(rank + 1.0)
    ideal_gains = sorted(relevant.values(), reverse=True)[:10]
    ideal = sum(
        gain / math.log2(rank + 1.0)
        for rank, gain in enumerate(ideal_gains, start=1)
    )
    ndcg = dcg / ideal if ideal > 0.0 else 0.0

    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(doc_ids[:100], start=1):
        if doc_id in rel_set:
            hits += 1
            precision_sum += hits / rank
    ap = precision_sum / max(1, len(rel_set))
    return {
        'recall_at_100': recall,
        'mrr_at_20': mrr,
        'ndcg_at_10': ndcg,
        'map_at_100': ap,
    }


def run_profile_query(
    *,
    payloads: dict[tuple[int, int], EvidencePayload],
    raw_atoms: QueryAtoms,
    profile: tuple[int, int, int],
    top_k: int,
) -> tuple[Ranking, dict[str, float]]:
    query_budget, doc_budget, head_size = profile
    payload = payloads[(head_size, doc_budget)]
    query_atoms = clip_query_atoms(raw_atoms, query_budget)
    return payload.query(query_atoms, top_k=top_k)


def profile_observations(
    *,
    dataset: str,
    args: argparse.Namespace,
    low_profile: tuple[int, int, int],
    high_profile: tuple[int, int, int],
) -> tuple[Any, list[dict[str, Any]]]:
    bundle, rows, _config = build_rows_for_dataset(dataset, args)
    query_bundle = limit_bundle_queries(bundle, args.max_queries)
    doc_budgets = sorted({low_profile[1], high_profile[1]})
    head_sizes = sorted({low_profile[2], high_profile[2]})
    payloads = build_payload_grid(
        rows=rows,
        doc_ids=bundle.doc_ids,
        head_sizes=head_sizes,
        doc_budgets=doc_budgets,
    )
    observations: list[dict[str, Any]] = []
    high_reference = payloads[(high_profile[2], high_profile[1])]
    low_reference = payloads[(low_profile[2], low_profile[1])]
    for query in query_bundle.queries:
        raw_atoms = base_query_atoms(query_bundle, query)
        low_ranking, low_counters = run_profile_query(
            payloads=payloads,
            raw_atoms=raw_atoms,
            profile=low_profile,
            top_k=args.top_k,
        )
        high_ranking, high_counters = run_profile_query(
            payloads=payloads,
            raw_atoms=raw_atoms,
            profile=high_profile,
            top_k=args.top_k,
        )
        low_metrics = query_metrics(
            query_id=query.record_id,
            ranking=low_ranking,
            qrels=query_bundle.quality_qrels,
        )
        high_metrics = query_metrics(
            query_id=query.record_id,
            ranking=high_ranking,
            qrels=query_bundle.quality_qrels,
        )
        low_predicted = predicted_postings(
            payload=low_reference,
            query_atoms=raw_atoms,
            budget=low_profile[0],
        )
        high_predicted = predicted_postings(
            payload=high_reference,
            query_atoms=raw_atoms,
            budget=high_profile[0],
        )
        observations.append({
            'dataset': dataset,
            'query_id': query.record_id,
            'features': {
                'token_count': float(len(tokenize(query.text))),
                'entropy': query_entropy(raw_atoms),
                'top_mass': top_mass_ratio(raw_atoms),
                'low_predicted_postings': float(low_predicted),
                'high_predicted_postings': float(high_predicted),
                'coverage_slope': float(high_predicted - low_predicted)
                / max(1.0, high_profile[0] - low_profile[0]),
            },
            'low': {
                'metrics': low_metrics,
                'performance': low_counters,
                'ranking': low_ranking,
            },
            'high': {
                'metrics': high_metrics,
                'performance': high_counters,
                'ranking': high_ranking,
            },
        })
    return query_bundle, observations


def metric_utility(row: dict[str, float]) -> float:
    return (
        row['ndcg_at_10']
        + row['map_at_100']
        + 0.5 * row['mrr_at_20']
        + 0.25 * row['recall_at_100']
    )


def rule_candidates(observations: list[dict[str, Any]]) -> list[SelectorRule]:
    rules = [
        SelectorRule('always_low', lambda _features: False),
        SelectorRule('always_high', lambda _features: True),
    ]
    specs = [
        ('token_count', '>='),
        ('entropy', '>='),
        ('top_mass', '<='),
        ('low_predicted_postings', '>='),
        ('coverage_slope', '>='),
    ]
    for feature, direction in specs:
        values = sorted({row['features'][feature] for row in observations})
        if not values:
            continue
        indexes = [0.25, 0.5, 0.75]
        thresholds = sorted({
            values[min(len(values) - 1, int((len(values) - 1) * pct))]
            for pct in indexes
        })
        for threshold in thresholds:
            if direction == '>=':
                rules.append(SelectorRule(
                    f'{feature}>={threshold:.4g}',
                    lambda features, f=feature, t=threshold: features[f] >= t,
                ))
            else:
                rules.append(SelectorRule(
                    f'{feature}<={threshold:.4g}',
                    lambda features, f=feature, t=threshold: features[f] <= t,
                ))
    return rules


def aggregate_selected(
    observations: Sequence[dict[str, Any]],
    choose_high: Callable[[dict[str, float]], bool],
    *,
    bundles_by_dataset: dict[str, Any] | None = None,
    top_k: int = 100,
) -> dict[str, Any]:
    dataset_metrics: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )
    dataset_perf: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )
    dataset_high: dict[str, list[float]] = defaultdict(list)
    dataset_rankings: dict[str, Rankings] = defaultdict(dict)
    for row in observations:
        side = 'high' if choose_high(row['features']) else 'low'
        dataset = str(row['dataset'])
        dataset_high[dataset].append(1.0 if side == 'high' else 0.0)
        for key, value in row[side]['metrics'].items():
            dataset_metrics[dataset][key].append(float(value))
        for key, value in row[side]['performance'].items():
            dataset_perf[dataset][key].append(float(value))
        dataset_rankings[dataset][str(row['query_id'])] = row[side]['ranking']

    metric_means: dict[str, list[float]] = defaultdict(list)
    perf_means: dict[str, list[float]] = defaultdict(list)
    high_fractions: list[float] = []
    for dataset in sorted(dataset_metrics):
        if bundles_by_dataset is not None:
            evaluated = evaluate_run(
                bundle=bundles_by_dataset[dataset],
                rankings=dataset_rankings[dataset],
                performance={},
                top_k=top_k,
            )
            for key, value in evaluated.metrics.items():
                metric_means[key].append(float(value))
        else:
            for key, values in dataset_metrics[dataset].items():
                metric_means[key].append(mean(values))
        for key, values in dataset_perf[dataset].items():
            perf_means[key].append(mean(values))
        high_fractions.append(mean(dataset_high[dataset]))

    return {
        'metrics': {
            key: mean(values)
            for key, values in sorted(metric_means.items())
        },
        'performance': {
            key: mean(values)
            for key, values in sorted(perf_means.items())
        },
        'high_fraction': mean(high_fractions),
        'queries': len(observations),
        'datasets': len(dataset_metrics),
    }


def selector_objective(row: dict[str, Any], high: dict[str, Any]) -> float:
    quality = metric_utility(row['metrics'])
    high_quality = metric_utility(high['metrics'])
    postings = row['performance'].get('postings_touched', 0.0)
    high_postings = high['performance'].get('postings_touched', 1.0)
    cost_ratio = postings / max(1.0, high_postings)
    quality_loss = max(0.0, high_quality - quality)
    return quality - 0.18 * cost_ratio - 2.0 * quality_loss


def train_rule(observations: list[dict[str, Any]]) -> SelectorRule:
    high = aggregate_selected(observations, lambda _features: True)
    candidates = rule_candidates(observations)
    return max(
        candidates,
        key=lambda rule: selector_objective(
            aggregate_selected(observations, rule.predicate),
            high,
        ),
    )


def summarize_selector_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, list[float]] = defaultdict(list)
    perf: dict[str, list[float]] = defaultdict(list)
    high_fraction: list[float] = []
    for row in rows:
        high_fraction.append(float(row['selected']['high_fraction']))
        for key, value in row['selected']['metrics'].items():
            metrics[key].append(float(value))
        for key, value in row['selected']['performance'].items():
            perf[key].append(float(value))
    return {
        'metrics': {
            key: mean(values)
            for key, values in sorted(metrics.items())
        },
        'performance': {
            key: mean(values)
            for key, values in sorted(perf.items())
        },
        'mean_high_fraction': mean(high_fraction),
    }


def run_soft_selector(args: argparse.Namespace) -> dict[str, Any]:
    low_profile = (64, 96, 12)
    high_profile = (96, 128, 16)
    dataset_observations = {}
    bundles_by_dataset = {}
    for dataset in args.datasets:
        print(f'[{dataset}] M27 selector observations', flush=True)
        bundle, observations = profile_observations(
            dataset=dataset,
            args=args,
            low_profile=low_profile,
            high_profile=high_profile,
        )
        bundles_by_dataset[dataset] = bundle
        dataset_observations[dataset] = observations

    all_observations = [
        row
        for rows in dataset_observations.values()
        for row in rows
    ]
    low = aggregate_selected(
        all_observations,
        lambda _features: False,
        bundles_by_dataset=bundles_by_dataset,
        top_k=args.top_k,
    )
    high = aggregate_selected(
        all_observations,
        lambda _features: True,
        bundles_by_dataset=bundles_by_dataset,
        top_k=args.top_k,
    )
    global_rule = train_rule(all_observations)
    global_selected = aggregate_selected(
        all_observations,
        global_rule.predicate,
        bundles_by_dataset=bundles_by_dataset,
        top_k=args.top_k,
    )

    lodo_rows = []
    for dataset in args.datasets:
        train_rows = [
            row
            for name, rows in dataset_observations.items()
            if name != dataset
            for row in rows
        ]
        holdout_rows = dataset_observations[dataset]
        rule = train_rule(train_rows) if train_rows else global_rule
        holdout_bundles = {dataset: bundles_by_dataset[dataset]}
        lodo_rows.append({
            'dataset': dataset,
            'rule': rule.name,
            'selected': aggregate_selected(
                holdout_rows,
                rule.predicate,
                bundles_by_dataset=holdout_bundles,
                top_k=args.top_k,
            ),
            'low': aggregate_selected(
                holdout_rows,
                lambda _features: False,
                bundles_by_dataset=holdout_bundles,
                top_k=args.top_k,
            ),
            'high': aggregate_selected(
                holdout_rows,
                lambda _features: True,
                bundles_by_dataset=holdout_bundles,
                top_k=args.top_k,
            ),
        })

    lodo_summary = summarize_selector_rows(lodo_rows)
    quality_loss = {
        key: high['metrics'].get(key, 0.0) - global_selected['metrics'].get(key, 0.0)
        for key in INTERNAL_METRIC_KEYS
    }
    cost_drop = 1.0 - (
        global_selected['performance'].get('postings_touched', 0.0)
        / max(1.0, high['performance'].get('postings_touched', 1.0))
    )
    pass_gate = (
        cost_drop >= 0.20
        and quality_loss['recall_at_100'] <= 0.01
        and quality_loss['mrr_at_20'] <= 0.015
        and quality_loss['ndcg_at_10'] <= 0.015
        and quality_loss['map_at_100'] <= 0.025
    )
    return {
        'profiles': {
            'low': {
                'name': 'fixed_q64_d96_h12',
                'query_budget': low_profile[0],
                'doc_budget': low_profile[1],
                'head_size': low_profile[2],
            },
            'high': {
                'name': 'fixed_q96_d128_h16',
                'query_budget': high_profile[0],
                'doc_budget': high_profile[1],
                'head_size': high_profile[2],
            },
        },
        'global_rule': global_rule.name,
        'low': low,
        'high': high,
        'global_selected': global_selected,
        'quality_loss_vs_high': quality_loss,
        'postings_drop_vs_high': cost_drop,
        'lodo': lodo_rows,
        'lodo_summary': lodo_summary,
        'decision': 'promoted' if pass_gate else 'parked',
    }


def summarize_soft_from_existing() -> dict[str, Any]:
    payload = load_json(M26_SUMMARY)
    summary = payload['summary']
    high = summary['fixed_q96_d128_h16']
    low = summary.get('fixed_q64_d96_h12')
    adaptive = summary.get('adaptive_fanout')
    quality_loss = {
        key: high['metrics'].get(key, 0.0) - adaptive['metrics'].get(key, 0.0)
        for key in [
            'recall_at_100',
            'mrr_at_20',
            'ndcg_at_10',
            'map_at_100',
        ]
    }
    cost_drop = 1.0 - (
        adaptive['performance'].get('mean_postings_touched', 0.0)
        / max(1.0, high['performance'].get('mean_postings_touched', 1.0))
    )
    return {
        'high': high,
        'low': low,
        'adaptive_fanout': adaptive,
        'quality_loss_vs_high': quality_loss,
        'postings_drop_vs_high': cost_drop,
        'decision': 'parked',
        'note': 'existing heuristic only; run without --skip-soft-selector to train stump selector',
    }


def summarize_concept_control() -> dict[str, Any]:
    payload = load_json(M22_SUMMARY)
    quality_rows = payload['quality_rows']
    splade_rows = payload['splade_rows']
    payload_cost = payload['payload_cost']
    current_student = max(
        (row for row in quality_rows if 'student_atoms' in row['source']),
        key=ranking_score,
    )
    teacher = max(
        (row for row in quality_rows if row['source'] == 'bm25_teacher_sae'),
        key=ranking_score,
    )
    splade_control = max(
        (row for row in splade_rows if 'splade' in row['source']),
        key=ranking_score,
    )
    beats_student = (
        splade_control['ndcg@10'] >= current_student['ndcg@10']
        and splade_control['map@100'] >= current_student['map@100']
    )
    return {
        'teacher': canonical_quality(teacher),
        'current_student': canonical_quality(current_student),
        'splade_control': canonical_quality(splade_control),
        'splade_control_source': splade_control['source'],
        'payload_cost': payload_cost,
        'decision': 'promoted' if beats_student else 'parked',
        'reason': (
            'SPLADE control beats current student on ranking'
            if beats_student
            else 'SPLADE/concept control does not beat current student on ranking'
        ),
    }


def quality_row(row: dict[str, float]) -> str:
    return (
        f"{format_float(row.get('recall@100', row.get('recall_at_100', 0.0)))} | "
        f"{format_float(row.get('mrr@20', row.get('mrr_at_20', 0.0)))} | "
        f"{format_float(row.get('ndcg@10', row.get('ndcg_at_10', 0.0)))} | "
        f"{format_float(row.get('map@100', row.get('map_at_100', 0.0)))}"
    )


def render_report(payload: dict[str, Any]) -> str:
    text = payload['text_to_atoms']
    soft = payload['softsae_selector']
    concept = payload['concept_vocabulary']
    lines = [
        '# SAE M27 Exploration Closure Report',
        '',
        '## Scope',
        '',
        'This report executes the M27 closure harness. It is still model-side '
        'research; it does not freeze SQL/API, mutable index behavior, or a '
        'dense-removal product claim.',
        '',
        '## Text-To-Atoms Closure',
        '',
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Gate |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
        f"| `teacher_16384` | {quality_row(text['teacher_16384'])} | `reference` |",
        f"| `baseline_budget16` | {quality_row(text['baseline_budget16'])} | "
        f"`{text['baseline_gate']}` |",
        f"| `best_existing_student` | "
        f"{quality_row(text['best_existing_student']['quality'])} | "
        f"`{text['best_existing_gate']}` |",
        '',
        f"- scanned full15 student rows: `{text['scanned_full15_rows']}`",
        f"- best source: `{text['best_existing_student']['source']}`",
        f"- best path: `{text['best_existing_student']['path']}`",
        f"- decision: `{text['decision']}`",
        '',
        '## SoftSAE Learned Selector Closure',
        '',
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Postings | Candidates |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    if 'global_selected' in soft:
        for name in ['low', 'high', 'global_selected']:
            row = soft[name]
            perf = row['performance']
            lines.append(
                f"| `{name}` | {quality_row(row['metrics'])} | "
                f"{format_float(perf.get('postings_touched', 0.0))} | "
                f"{format_float(perf.get('candidate_docs', 0.0))} |"
            )
        lines.extend([
            '',
            f"- global selector rule: `{soft['global_rule']}`",
            f"- postings drop vs high: "
            f"`{format_float(soft['postings_drop_vs_high'])}`",
            f"- decision: `{soft['decision']}`",
        ])
    else:
        row = soft['adaptive_fanout']
        high = soft['high']
        lines.extend([
            f"| `fixed_high` | {quality_row(high['metrics'])} | "
            f"{format_float(high['performance'].get('mean_postings_touched', 0.0))} | "
            f"{format_float(high['performance'].get('mean_candidate_docs', 0.0))} |",
            f"| `adaptive_fanout` | {quality_row(row['metrics'])} | "
            f"{format_float(row['performance'].get('mean_postings_touched', 0.0))} | "
            f"{format_float(row['performance'].get('mean_candidate_docs', 0.0))} |",
            '',
            f"- postings drop vs high: "
            f"`{format_float(soft['postings_drop_vs_high'])}`",
            f"- decision: `{soft['decision']}`",
        ])
    lines.extend([
        '',
        '## Concept Vocabulary Closure',
        '',
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
        f"| `teacher` | {quality_row(concept['teacher'])} |",
        f"| `current_student` | {quality_row(concept['current_student'])} |",
        f"| `{concept['splade_control_source']}` | "
        f"{quality_row(concept['splade_control'])} |",
        '',
        f"- decision: `{concept['decision']}`",
        f"- reason: {concept['reason']}",
        '',
        '## Final Exit Decision',
        '',
    ])
    final_decision = payload['final_decision']
    lines.extend([
        f"`{final_decision}`",
        '',
        'The exit decision is intentionally conservative. A query-time dense '
        'dependency cannot be removed until the direct text-to-atoms path '
        'passes the ranking-quality gate.',
        '',
        '## Artifacts',
        '',
        f"- JSON: `{payload['artifacts']['json']}`",
        f"- Stable root: `{payload['artifacts']['stable_root']}`",
    ])
    return '\n'.join(lines) + '\n'


def final_decision(payload: dict[str, Any]) -> str:
    text_decision = payload['text_to_atoms']['decision']
    concept_decision = payload['concept_vocabulary']['decision']
    if text_decision == 'promoted':
        return 'text-to-atoms promoted'
    if concept_decision == 'promoted':
        return 'teacher-only harness promoted'
    return 'dense-removal not ready'


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.stable_root.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': list(args.datasets),
            'run_name': args.run_name,
            'max_queries': args.max_queries,
            'skip_soft_selector': args.skip_soft_selector,
        },
        'text_to_atoms': summarize_text_to_atoms(),
        'softsae_selector': (
            summarize_soft_from_existing()
            if args.skip_soft_selector
            else run_soft_selector(args)
        ),
        'concept_vocabulary': summarize_concept_control(),
    }
    payload['final_decision'] = final_decision(payload)
    json_path = args.output_dir / 'm27_exploration_closure.json'
    payload['artifacts'] = {
        'json': str(json_path),
        'stable_root': str(args.stable_root),
    }
    write_json(json_path, payload)
    write_json(args.stable_root / 'm27_exploration_closure.json', payload)
    report = render_report(payload)
    args.report.write_text(report, encoding='utf-8')
    (args.stable_root / args.report.name).write_text(report, encoding='utf-8')
    print(f'wrote M27 closure report -> {args.report}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
