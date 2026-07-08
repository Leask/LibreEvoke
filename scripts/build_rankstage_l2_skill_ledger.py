#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from rankstage_l_common import (
    METRIC_KEYS,
    cohort_for_first_positive,
    dataset_from_id,
    first_positive_rank,
    per_query_metrics,
    read_jsonl,
    split_for_query,
    stable_bucket,
    summarize_metric_rows,
    write_csv,
    write_json,
    write_jsonl,
)


DEFAULT_MANIFEST = Path(
    '/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/'
    'rankstage_l_eval_manifest.json'
)
DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l2-phase0-skill-ledger-v1')
EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build RankStage-L2 teacher-skill decomposition and counterfactual slate ledger.'
    )
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--label', required=True)
    parser.add_argument('--split', choices=('all', 'train', 'validation', 'test'), default='validation')
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument(
        '--score-set',
        action='append',
        default=[],
        metavar='NAME=PATH',
        help='Raw teacher score cache. May be referenced by --variant.',
    )
    parser.add_argument(
        '--variant',
        action='append',
        default=[],
        metavar='NAME=SCORE_SET:DEPTH:ALPHA',
        help='Counterfactual variant derived from a score set and negative_log_rank alpha.',
    )
    parser.add_argument(
        '--package-candidates',
        type=Path,
        help='Optional P14/Pxx cascade candidate_rows.jsonl for the same split.',
    )
    parser.add_argument(
        '--classify-local20-variant',
        default='',
        help='Variant used as the local20 teacher for A/B/C/D skill classification.',
    )
    parser.add_argument(
        '--classify-depth-variant',
        default='',
        help='Variant used as the depth teacher for A/B/C/D skill classification.',
    )
    parser.add_argument('--candidate-depth', type=int, default=100)
    parser.add_argument('--max-queries-per-surface', type=int, default=0)
    return parser.parse_args()


def should_include(row: dict[str, Any], split: str) -> bool:
    if split == 'all':
        return True
    return split_for_query(str(row.get('query_id') or '')) == split


def parse_score_sets(specs: Sequence[str]) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for spec in specs:
        if '=' not in spec:
            raise ValueError(f'invalid --score-set {spec!r}; expected NAME=PATH')
        name, path = spec.split('=', 1)
        name = name.strip()
        if not name:
            raise ValueError(f'invalid --score-set {spec!r}; empty name')
        if name in output:
            raise ValueError(f'duplicate score-set name: {name}')
        output[name] = Path(path)
    return output


def parse_variants(specs: Sequence[str], score_sets: dict[str, Path]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for spec in specs:
        if '=' not in spec:
            raise ValueError(
                f'invalid --variant {spec!r}; expected NAME=SCORE_SET:DEPTH:ALPHA'
            )
        name, body = spec.split('=', 1)
        name = name.strip()
        parts = body.split(':')
        if len(parts) != 3:
            raise ValueError(
                f'invalid --variant {spec!r}; expected NAME=SCORE_SET:DEPTH:ALPHA'
            )
        score_set, depth_text, alpha_text = parts
        if name in seen:
            raise ValueError(f'duplicate variant name: {name}')
        if score_set not in score_sets:
            raise ValueError(f'variant {name} references unknown score-set {score_set!r}')
        output.append({
            'name': name,
            'score_set': score_set,
            'depth': int(depth_text),
            'alpha': float(alpha_text),
        })
        seen.add(name)
    return output


def load_score_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(path):
        surface = str(row.get('surface') or '')
        query_id = str(row.get('query_id') or '')
        if surface and query_id:
            rows[(surface, query_id)] = row
    return rows


def load_package_rows(path: Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    if path is None:
        return {}
    return load_score_rows(path)


def prior_value(rank: int) -> float:
    return -math.log(float(rank))


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    try:
        output = float(value)
    except (TypeError, ValueError):
        return default
    return output if math.isfinite(output) else default


def safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == '':
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def score_map(score_row: dict[str, Any]) -> dict[str, float]:
    doc_ids = [str(value) for value in score_row.get('candidate_doc_ids') or []]
    scores = [safe_float(value, default=float('nan')) for value in score_row.get('scores') or []]
    return {
        doc_id: score
        for doc_id, score in zip(doc_ids, scores)
        if math.isfinite(score)
    }


def aligned_calibrated_scores(
    *,
    doc_ids: Sequence[str],
    score_row: dict[str, Any],
    depth: int,
    alpha: float,
) -> tuple[list[float], list[str]]:
    by_doc = score_map(score_row)
    active_depth = min(depth, len(doc_ids))
    scores: list[float] = []
    missing: list[str] = []
    for index, doc_id in enumerate(doc_ids[:active_depth], start=1):
        if doc_id not in by_doc:
            missing.append(doc_id)
            scores.append(float('-inf'))
            continue
        scores.append(float(by_doc[doc_id]) + float(alpha) * prior_value(index))
    return scores, missing


def order_for_scores(scores: Sequence[float], *, depth: int, total_docs: int) -> list[int]:
    active_depth = min(depth, total_docs, len(scores))
    head = list(range(active_depth))
    head.sort(key=lambda index: (-float(scores[index]), index))
    return head + list(range(active_depth, total_docs))


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def pstdev(values: Sequence[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def softmax_entropy(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return 0.0
    peak = max(finite)
    weights = [math.exp(value - peak) for value in finite]
    total = sum(weights)
    if total <= 0.0:
        return 0.0
    probs = [weight / total for weight in weights]
    return -sum(prob * math.log(prob) for prob in probs if prob > 0.0)


def metric_delta(base: dict[str, Any], candidate: dict[str, Any], key: str) -> float:
    return float(candidate.get(key, 0.0)) - float(base.get(key, 0.0))


def lost_positive_counts(
    labels: Sequence[float],
    candidate_order: Sequence[int],
    *,
    original_limit: int,
    candidate_limit: int,
) -> int:
    original_positive_docs = {
        index
        for index, label in enumerate(labels[:original_limit])
        if float(label) > 0.0
    }
    candidate_top_docs = set(candidate_order[:candidate_limit])
    return len(original_positive_docs - candidate_top_docs)


def positive_original_ranks_in_top(
    labels: Sequence[float],
    order: Sequence[int],
    *,
    top_k: int,
) -> list[int]:
    return [
        index + 1
        for index in order[:top_k]
        if index < len(labels) and float(labels[index]) > 0.0
    ]


def evaluate_variant(
    *,
    variant: dict[str, Any],
    score_row: dict[str, Any] | None,
    doc_ids: Sequence[str],
    labels: Sequence[float],
    baseline_metrics: dict[str, Any],
) -> dict[str, Any]:
    depth = int(variant['depth'])
    alpha = float(variant['alpha'])
    name = str(variant['name'])
    if score_row is None:
        return {
            'name': name,
            'available': False,
            'missing_reason': 'missing_score_row',
            'depth': depth,
            'alpha': alpha,
        }
    active_scores, missing = aligned_calibrated_scores(
        doc_ids=doc_ids,
        score_row=score_row,
        depth=depth,
        alpha=alpha,
    )
    if missing:
        return {
            'name': name,
            'available': False,
            'missing_reason': 'missing_active_docs',
            'missing_active_doc_count': len(missing),
            'missing_active_doc_samples': missing[:10],
            'depth': depth,
            'alpha': alpha,
        }
    order = order_for_scores(active_scores, depth=depth, total_docs=len(doc_ids))
    reranked_labels = [float(labels[index]) for index in order]
    metrics = per_query_metrics(reranked_labels)
    top20_original_ranks = [index + 1 for index in order[:20]]
    promoted = [rank for rank in top20_original_ranks if rank > 20]
    promoted_21_50 = [rank for rank in promoted if rank <= 50]
    promoted_51_100 = [rank for rank in promoted if rank > 50]
    sorted_scores = [active_scores[index] for index in order[: len(active_scores)]]
    rank_by_index = {index: rank for rank, index in enumerate(order, start=1)}
    positive_top20_original_ranks = positive_original_ranks_in_top(
        labels,
        order,
        top_k=20,
    )
    row: dict[str, Any] = {
        'name': name,
        'available': True,
        'depth': depth,
        'alpha': alpha,
        'metrics': metrics,
        'deltas': {
            key: metric_delta(baseline_metrics, metrics, key)
            for key in METRIC_KEYS
        },
        'delta_first_positive_rank': (
            None
            if baseline_metrics.get('first_positive_rank') is None
            or metrics.get('first_positive_rank') is None
            else int(baseline_metrics['first_positive_rank']) - int(metrics['first_positive_rank'])
        ),
        'lost_hit@20': int(float(baseline_metrics['hit@20']) > float(metrics['hit@20'])),
        'lost_hit@50': int(float(baseline_metrics['hit@50']) > float(metrics['hit@50'])),
        'lost_hit@100': int(float(baseline_metrics['hit@100']) > float(metrics['hit@100'])),
        'lost_top20_positive_count': lost_positive_counts(
            labels,
            order,
            original_limit=20,
            candidate_limit=20,
        ),
        'lost_top50_positive_count': lost_positive_counts(
            labels,
            order,
            original_limit=50,
            candidate_limit=50,
        ),
        'top20_original_ranks': top20_original_ranks,
        'top20_original_rank_mean': mean([float(value) for value in top20_original_ranks]),
        'top20_original_rank_max': max(top20_original_ranks) if top20_original_ranks else 0,
        'original_top20_retained_count': 20 - len(promoted),
        'promoted_to_top20_count': len(promoted),
        'promoted_21_50_count': len(promoted_21_50),
        'promoted_51_100_count': len(promoted_51_100),
        'positive_top20_original_ranks': positive_top20_original_ranks,
        'rescued_positive_21_100_count': sum(
            1 for rank in positive_top20_original_ranks if 21 <= rank <= 100
        ),
        'score_mean_top20': mean(sorted_scores[:20]),
        'score_mean_21_depth': mean(sorted_scores[20:depth]),
        'score_std_depth': pstdev(active_scores),
        'score_range_depth': max(active_scores) - min(active_scores) if active_scores else 0.0,
        'score_entropy_top20': softmax_entropy(sorted_scores[:20]),
        'score_margin_20_21': (
            sorted_scores[19] - sorted_scores[20] if len(sorted_scores) >= 21 else 0.0
        ),
        'rank_by_doc': {str(doc_ids[index]): int(rank) for index, rank in rank_by_index.items()},
        'score_by_doc': {
            str(doc_ids[index]): float(score)
            for index, score in enumerate(active_scores)
        },
        'order_doc_ids_top20': [str(doc_ids[index]) for index in order[:20]],
        'order_original_ranks_top20': top20_original_ranks,
    }
    return row


def package_info(
    package_row: dict[str, Any] | None,
    *,
    doc_ids: Sequence[str],
) -> dict[str, Any]:
    if package_row is None:
        return {'available': False}
    emitted_doc_ids = [str(value) for value in package_row.get('candidate_doc_ids') or []]
    final_rank_by_doc = {
        doc_id: rank
        for rank, doc_id in enumerate(emitted_doc_ids, start=1)
    }
    original_ranks = [safe_int(value) for value in package_row.get('rankstage_l_original_ranks') or []]
    if original_ranks:
        final_rank_by_original = {
            original_rank: rank
            for rank, original_rank in enumerate(original_ranks, start=1)
        }
    else:
        original_by_doc = {doc_id: index for index, doc_id in enumerate(doc_ids, start=1)}
        final_rank_by_original = {
            original_by_doc[doc_id]: rank
            for rank, doc_id in enumerate(emitted_doc_ids, start=1)
            if doc_id in original_by_doc
        }
    cascade = package_row.get('rankstage_l_cascade') or {}
    gate = cascade.get('gate') or {}
    gate_reasons: list[str] = []
    for child in gate.get('children') or []:
        if child.get('enabled'):
            gate_reasons.append(
                '{expression}:{value}:{passed}'.format(
                    expression=child.get('expression'),
                    value=child.get('value'),
                    passed=child.get('passed'),
                )
            )
    return {
        'available': True,
        'action': cascade.get('action'),
        'policy': cascade.get('policy'),
        'source_score_model_id': cascade.get('source_score_model_id'),
        'gate_expression': gate.get('expression'),
        'gate_passed': gate.get('passed'),
        'gate_reasons': gate_reasons,
        'top20_membership_preserved': cascade.get('top20_membership_preserved'),
        'final_top20_original_ranks': original_ranks[:20],
        'final_rank_by_doc': final_rank_by_doc,
        'final_rank_by_original': final_rank_by_original,
    }


def pick_variant_name(names: Sequence[str], explicit: str, token: str) -> str | None:
    if explicit:
        return explicit
    for name in names:
        if token in name:
            return name
    return None


def classify_skill(
    *,
    baseline_metrics: dict[str, Any],
    variants_by_name: dict[str, dict[str, Any]],
    local_name: str | None,
    depth_name: str | None,
) -> tuple[str, str]:
    local = variants_by_name.get(local_name or '')
    depth = variants_by_name.get(depth_name or '')
    if not local or not local.get('available') or not depth or not depth.get('available'):
        return 'unknown_missing_variant', 'fallback'
    local_delta = float(local['deltas']['ndcg@20'])
    depth_delta = float(depth['deltas']['ndcg@20'])
    depth_extra = depth_delta - local_delta
    local_gain = local_delta > EPS
    depth_gain = depth_delta > EPS
    depth_rescue = int(depth.get('rescued_positive_21_100_count') or 0) > 0
    depth_unsafe = (
        int(depth.get('lost_hit@20') or 0) > 0
        or int(depth.get('lost_hit@50') or 0) > 0
        or int(depth.get('lost_top20_positive_count') or 0) > 0
        or int(depth.get('lost_top50_positive_count') or 0) > 0
    )
    if local_gain and (not depth_gain or depth_extra <= EPS) and not depth_rescue:
        return 'A_local20_only_gain', 'local20'
    if depth_gain and depth_rescue and not depth_unsafe:
        return 'B_safe_depth_gain', 'depth100'
    if depth_gain and depth_unsafe:
        return 'C_unsafe_depth', 'local20' if local_gain else 'fallback'
    if local_gain:
        return 'A_local20_only_gain', 'local20'
    if depth_gain and not depth_unsafe:
        return 'B_safe_depth_gain', 'depth100'
    _ = baseline_metrics
    return 'D_noop_or_harmful', 'fallback'


def variant_csv_fields(variant: dict[str, Any]) -> dict[str, Any]:
    name = str(variant['name'])
    if not variant.get('available'):
        return {
            f'{name}_available': 0,
            f'{name}_missing_reason': variant.get('missing_reason'),
        }
    metrics = variant['metrics']
    deltas = variant['deltas']
    return {
        f'{name}_available': 1,
        f'{name}_first_positive_rank': metrics.get('first_positive_rank'),
        f'{name}_ndcg@10': metrics.get('ndcg@10'),
        f'{name}_ndcg@20': metrics.get('ndcg@20'),
        f'{name}_ndcg@100': metrics.get('ndcg@100'),
        f'{name}_mrr@20': metrics.get('mrr@20'),
        f'{name}_hit@20': metrics.get('hit@20'),
        f'{name}_hit@50': metrics.get('hit@50'),
        f'{name}_hit@100': metrics.get('hit@100'),
        f'{name}_delta_ndcg@10': deltas.get('ndcg@10'),
        f'{name}_delta_ndcg@20': deltas.get('ndcg@20'),
        f'{name}_delta_ndcg@100': deltas.get('ndcg@100'),
        f'{name}_delta_mrr@20': deltas.get('mrr@20'),
        f'{name}_delta_hit@20': deltas.get('hit@20'),
        f'{name}_delta_hit@50': deltas.get('hit@50'),
        f'{name}_delta_hit@100': deltas.get('hit@100'),
        f'{name}_lost_hit@20': variant.get('lost_hit@20'),
        f'{name}_lost_hit@50': variant.get('lost_hit@50'),
        f'{name}_lost_hit@100': variant.get('lost_hit@100'),
        f'{name}_lost_top20_positive_count': variant.get('lost_top20_positive_count'),
        f'{name}_lost_top50_positive_count': variant.get('lost_top50_positive_count'),
        f'{name}_promoted_to_top20_count': variant.get('promoted_to_top20_count'),
        f'{name}_promoted_21_50_count': variant.get('promoted_21_50_count'),
        f'{name}_promoted_51_100_count': variant.get('promoted_51_100_count'),
        f'{name}_rescued_positive_21_100_count': variant.get('rescued_positive_21_100_count'),
        f'{name}_top20_original_rank_mean': variant.get('top20_original_rank_mean'),
        f'{name}_top20_original_rank_max': variant.get('top20_original_rank_max'),
        f'{name}_score_mean_top20': variant.get('score_mean_top20'),
        f'{name}_score_entropy_top20': variant.get('score_entropy_top20'),
        f'{name}_score_margin_20_21': variant.get('score_margin_20_21'),
        f'{name}_positive_top20_original_ranks': ','.join(
            str(value) for value in variant.get('positive_top20_original_ranks') or []
        ),
        f'{name}_top20_original_ranks': ','.join(
            str(value) for value in variant.get('top20_original_ranks') or []
        ),
    }


def candidate_ledger(
    *,
    doc_ids: Sequence[str],
    labels: Sequence[float],
    bm25_scores: Sequence[float],
    dense_scores: Sequence[float],
    variants: Sequence[dict[str, Any]],
    package: dict[str, Any],
    candidate_depth: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    active_depth = min(candidate_depth, len(doc_ids), len(labels))
    for index in range(active_depth):
        doc_id = str(doc_ids[index])
        row: dict[str, Any] = {
            'doc_id': doc_id,
            'original_rank': index + 1,
            'label': float(labels[index]),
            'bm25_score': bm25_scores[index] if index < len(bm25_scores) else None,
            'dense_score': dense_scores[index] if index < len(dense_scores) else None,
        }
        for variant in variants:
            name = str(variant['name'])
            if not variant.get('available'):
                continue
            row[f'{name}_score'] = variant.get('score_by_doc', {}).get(doc_id)
            row[f'{name}_rank'] = variant.get('rank_by_doc', {}).get(doc_id)
            rank = row.get(f'{name}_rank')
            row[f'{name}_in_top20'] = bool(rank is not None and int(rank) <= 20)
        if package.get('available'):
            row['package_final_rank'] = package.get('final_rank_by_doc', {}).get(doc_id)
            row['package_final_rank_from_original'] = package.get('final_rank_by_original', {}).get(index + 1)
        rows.append(row)
    return rows


def read_manifest_rows(args: argparse.Namespace) -> Iterable[tuple[str, dict[str, Any]]]:
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    for surface, info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        rows = [
            row
            for row in read_jsonl(Path(info['candidate_rows']))
            if should_include(row, args.split)
        ]
        rows.sort(
            key=lambda row: (
                stable_bucket(str(row.get('query_id') or '')),
                str(row.get('query_id') or ''),
            )
        )
        if args.max_queries_per_surface > 0:
            rows = rows[: args.max_queries_per_surface]
        for row in rows:
            yield surface, row


def build_ledger(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    score_sets = parse_score_sets(args.score_set)
    variants = parse_variants(args.variant, score_sets)
    if not variants:
        raise ValueError('at least one --variant is required')

    score_rows_by_set = {
        name: load_score_rows(path)
        for name, path in score_sets.items()
    }
    package_rows = load_package_rows(args.package_candidates)
    variant_names = [str(variant['name']) for variant in variants]
    local_name = pick_variant_name(variant_names, args.classify_local20_variant, 'local20')
    depth_name = pick_variant_name(variant_names, args.classify_depth_variant, 'depth100')

    query_rows: list[dict[str, Any]] = []
    slate_rows: list[dict[str, Any]] = []
    coverage: Counter[str] = Counter()
    for surface, source_row in read_manifest_rows(args):
        coverage['input_queries'] += 1
        query_id = str(source_row.get('query_id') or '')
        row_key = (surface, query_id)
        doc_ids = [str(value) for value in source_row.get('candidate_doc_ids') or []]
        labels = [safe_float(value) for value in source_row.get('labels') or []]
        bm25_scores = [safe_float(value) for value in source_row.get('bm25_scores') or []]
        dense_scores = [safe_float(value) for value in source_row.get('dense_scores') or []]
        active_depth = min(args.candidate_depth, len(doc_ids), len(labels))
        doc_ids = doc_ids[:active_depth]
        labels = labels[:active_depth]
        bm25_scores = bm25_scores[:active_depth]
        dense_scores = dense_scores[:active_depth]
        if len(doc_ids) < 2:
            coverage['too_few_docs'] += 1
            continue
        baseline_metrics = per_query_metrics(labels)
        baseline_first_rank = baseline_metrics.get('first_positive_rank')
        baseline_cohort = cohort_for_first_positive(
            int(baseline_first_rank) if baseline_first_rank is not None else None
        )
        evaluated_variants: list[dict[str, Any]] = []
        for variant in variants:
            score_row = score_rows_by_set[str(variant['score_set'])].get(row_key)
            evaluated = evaluate_variant(
                variant=variant,
                score_row=score_row,
                doc_ids=doc_ids,
                labels=labels,
                baseline_metrics=baseline_metrics,
            )
            evaluated_variants.append(evaluated)
            if evaluated.get('available'):
                coverage[f"variant_available:{variant['name']}"] += 1
            else:
                coverage[f"variant_missing:{variant['name']}:{evaluated.get('missing_reason')}"] += 1

        variants_by_name = {str(row['name']): row for row in evaluated_variants}
        skill_class, policy_label = classify_skill(
            baseline_metrics=baseline_metrics,
            variants_by_name=variants_by_name,
            local_name=local_name,
            depth_name=depth_name,
        )
        package = package_info(package_rows.get(row_key), doc_ids=doc_ids)
        coverage[f'skill_class:{skill_class}'] += 1
        coverage[f'counterfactual_action:{policy_label}'] += 1
        if package.get('available'):
            coverage[f"package_action:{package.get('action')}"] += 1
        else:
            coverage['package_missing'] += 1

        base_row: dict[str, Any] = {
            'surface': surface,
            'query_id': query_id,
            'split': split_for_query(query_id),
            'dataset': dataset_from_id(query_id),
            'source_family': str(source_row.get('source_family') or ''),
            'candidate_depth': len(source_row.get('candidate_doc_ids') or []),
            'ledger_candidate_depth': active_depth,
            'baseline_cohort': baseline_cohort,
            'b800_first_positive_rank': baseline_metrics.get('first_positive_rank'),
            'b800_ndcg@10': baseline_metrics.get('ndcg@10'),
            'b800_ndcg@20': baseline_metrics.get('ndcg@20'),
            'b800_ndcg@100': baseline_metrics.get('ndcg@100'),
            'b800_mrr@20': baseline_metrics.get('mrr@20'),
            'b800_hit@20': baseline_metrics.get('hit@20'),
            'b800_hit@50': baseline_metrics.get('hit@50'),
            'b800_hit@100': baseline_metrics.get('hit@100'),
            'skill_class': skill_class,
            'counterfactual_action_label': policy_label,
            'package_available': int(bool(package.get('available'))),
            'package_action': package.get('action'),
            'package_gate_passed': package.get('gate_passed'),
            'package_gate_expression': package.get('gate_expression'),
            'package_top20_membership_preserved': package.get('top20_membership_preserved'),
            'package_gate_reasons': ';'.join(str(value) for value in package.get('gate_reasons') or []),
            'package_final_top20_original_ranks': ','.join(
                str(value) for value in package.get('final_top20_original_ranks') or []
            ),
        }
        for variant in evaluated_variants:
            base_row.update(variant_csv_fields(variant))
        query_rows.append(base_row)
        slate_rows.append({
            'surface': surface,
            'query_id': query_id,
            'split': split_for_query(query_id),
            'dataset': dataset_from_id(query_id),
            'source_family': str(source_row.get('source_family') or ''),
            'baseline_cohort': baseline_cohort,
            'baseline_metrics': baseline_metrics,
            'skill_class': skill_class,
            'counterfactual_action_label': policy_label,
            'package': {
                key: value
                for key, value in package.items()
                if key not in {'final_rank_by_doc', 'final_rank_by_original'}
            },
            'variants': [
                {
                    key: value
                    for key, value in variant.items()
                    if key not in {'rank_by_doc', 'score_by_doc'}
                }
                for variant in evaluated_variants
            ],
            'candidates': candidate_ledger(
                doc_ids=doc_ids,
                labels=labels,
                bm25_scores=bm25_scores,
                dense_scores=dense_scores,
                variants=evaluated_variants,
                package=package,
                candidate_depth=args.candidate_depth,
            ),
        })
        coverage['ledger_queries'] += 1

    summary = summarize(args, score_sets, variants, query_rows, coverage, local_name, depth_name)
    return query_rows, slate_rows, summary


def summarize(
    args: argparse.Namespace,
    score_sets: dict[str, Path],
    variants: Sequence[dict[str, Any]],
    query_rows: Sequence[dict[str, Any]],
    coverage: Counter[str],
    local_name: str | None,
    depth_name: str | None,
) -> dict[str, Any]:
    by_skill = Counter(str(row.get('skill_class') or 'unknown') for row in query_rows)
    by_action = Counter(str(row.get('counterfactual_action_label') or 'unknown') for row in query_rows)
    by_package_action = Counter(str(row.get('package_action') or 'missing') for row in query_rows)
    by_cohort = Counter(str(row.get('baseline_cohort') or 'unknown') for row in query_rows)

    variant_summaries: dict[str, Any] = {}
    for variant in variants:
        name = str(variant['name'])
        available = [row for row in query_rows if safe_int(row.get(f'{name}_available')) == 1]
        if not available:
            variant_summaries[name] = {'queries': 0}
            continue
        metric_rows = [
            {
                'ndcg@10': safe_float(row.get(f'{name}_ndcg@10')),
                'ndcg@20': safe_float(row.get(f'{name}_ndcg@20')),
                'ndcg@100': safe_float(row.get(f'{name}_ndcg@100')),
                'mrr@20': safe_float(row.get(f'{name}_mrr@20')),
                'hit@20': safe_float(row.get(f'{name}_hit@20')),
                'hit@50': safe_float(row.get(f'{name}_hit@50')),
                'hit@100': safe_float(row.get(f'{name}_hit@100')),
            }
            for row in available
        ]
        variant_summaries[name] = {
            'queries': len(available),
            'mean_delta_ndcg@20': mean([
                safe_float(row.get(f'{name}_delta_ndcg@20')) for row in available
            ]),
            'mean_delta_hit@20': mean([
                safe_float(row.get(f'{name}_delta_hit@20')) for row in available
            ]),
            'lost_hit@20': sum(safe_int(row.get(f'{name}_lost_hit@20')) for row in available),
            'lost_hit@50': sum(safe_int(row.get(f'{name}_lost_hit@50')) for row in available),
            'lost_hit@100': sum(safe_int(row.get(f'{name}_lost_hit@100')) for row in available),
            'lost_top20_positive_count': sum(
                safe_int(row.get(f'{name}_lost_top20_positive_count')) for row in available
            ),
            'lost_top50_positive_count': sum(
                safe_int(row.get(f'{name}_lost_top50_positive_count')) for row in available
            ),
            'rescued_positive_21_100_count': sum(
                safe_int(row.get(f'{name}_rescued_positive_21_100_count')) for row in available
            ),
            'metrics': summarize_metric_rows(metric_rows),
        }

    return {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'manifest': str(args.manifest),
        'split': args.split,
        'surfaces': args.surface,
        'candidate_depth': args.candidate_depth,
        'score_sets': {name: str(path) for name, path in score_sets.items()},
        'variants': list(variants),
        'classify_local20_variant': local_name,
        'classify_depth_variant': depth_name,
        'package_candidates': str(args.package_candidates) if args.package_candidates else None,
        'coverage': dict(sorted(coverage.items())),
        'by_skill_class': dict(sorted(by_skill.items())),
        'by_counterfactual_action': dict(sorted(by_action.items())),
        'by_package_action': dict(sorted(by_package_action.items())),
        'by_baseline_cohort': dict(sorted(by_cohort.items())),
        'variant_summaries': variant_summaries,
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6f}'
    if value is None:
        return ''
    return str(value)


def render_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> list[str]:
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join('---' if index == 0 else '---:' for index, _ in enumerate(columns)) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(fmt(row.get(column)) for column in columns) + ' |')
    return lines


def render_report(summary: dict[str, Any]) -> str:
    variant_rows = []
    for name, row in summary.get('variant_summaries', {}).items():
        variant_rows.append({
            'variant': name,
            **row,
        })
    lines = [
        f"# RankStage-L2 Phase 0 Skill Ledger: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- split: `{summary['split']}`",
        f"- candidate_depth: `{summary['candidate_depth']}`",
        f"- classify_local20_variant: `{summary.get('classify_local20_variant')}`",
        f"- classify_depth_variant: `{summary.get('classify_depth_variant')}`",
        '',
        '## Skill Classes',
        '',
        *render_table(
            [
                {'skill_class': key, 'queries': value}
                for key, value in summary.get('by_skill_class', {}).items()
            ],
            ['skill_class', 'queries'],
        ),
        '',
        '## Counterfactual Actions',
        '',
        *render_table(
            [
                {'action': key, 'queries': value}
                for key, value in summary.get('by_counterfactual_action', {}).items()
            ],
            ['action', 'queries'],
        ),
        '',
        '## Variants',
        '',
        *render_table(
            variant_rows,
            [
                'variant',
                'queries',
                'mean_delta_ndcg@20',
                'mean_delta_hit@20',
                'lost_hit@20',
                'lost_hit@50',
                'lost_hit@100',
                'lost_top20_positive_count',
                'lost_top50_positive_count',
                'rescued_positive_21_100_count',
            ],
        ),
        '',
        '## Coverage',
        '',
        '```json',
        json.dumps(summary.get('coverage', {}), indent=2, sort_keys=True),
        '```',
        '',
    ]
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    query_rows, slate_rows, summary = build_ledger(args)
    query_csv = args.output_root / f'{args.label}_query_ledger.csv'
    query_jsonl = args.output_root / f'{args.label}_query_ledger.jsonl'
    slate_jsonl = args.output_root / f'{args.label}_counterfactual_slate.jsonl'
    summary_path = args.output_root / f'{args.label}_summary.json'
    report_path = args.output_root / f'{args.label}_report.zh.md'
    summary['outputs'] = {
        'query_ledger_csv': str(query_csv),
        'query_ledger_jsonl': str(query_jsonl),
        'counterfactual_slate_jsonl': str(slate_jsonl),
        'summary_json': str(summary_path),
        'report': str(report_path),
    }
    write_csv(query_csv, query_rows)
    write_jsonl(query_jsonl, query_rows)
    write_jsonl(slate_jsonl, slate_rows)
    write_json(summary_path, summary)
    report_path.write_text(render_report(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
