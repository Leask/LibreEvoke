#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence, TextIO


DEFAULT_KS = (20, 50, 100)
DEFAULT_PROFILES = ('m6e', 'm7f', 'm7i')


@dataclass(frozen=True)
class PolicySpec:
    name: str
    description: str
    weights: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'QA M7 Stage2 B8c no-training calibrated fusion smoke. '
            'Streams the B8 candidate feature table, evaluates fixed rank/score '
            'fusion policies, and selects policies only from held-in splits.'
        ),
    )
    parser.add_argument('--feature-table', type=Path, required=True)
    parser.add_argument('--balanced-query-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ks', default=','.join(str(k) for k in DEFAULT_KS))
    parser.add_argument(
        '--loss-penalty',
        type=float,
        default=0.10,
        help='Small quality-first penalty applied to loss@100 during policy selection.',
    )
    return parser.parse_args()


def parse_ks(raw: str) -> list[int]:
    values = [int(part) for part in raw.split(',') if part.strip()]
    if not values:
        raise ValueError('no --ks values provided')
    if any(value <= 0 for value in values):
        raise ValueError(f'ks must be positive: {values}')
    return sorted(set(values))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_tsv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(format_value(row.get(column)) for column in columns) + '\n')


def format_value(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.8g}'
    return str(value)


def open_text(path: Path) -> TextIO:
    if path.suffix == '.gz':
        return gzip.open(path, 'rt', encoding='utf-8', newline='')
    return path.open(encoding='utf-8', newline='')


def parse_optional_int(value: Any) -> int | None:
    if value is None or value == '':
        return None
    return int(float(value))


def parse_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    return float(value)


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {'1', 'true', 'yes'}


def k60(value: Any) -> float:
    rank = parse_optional_int(value)
    if rank is None or rank <= 0:
        return 0.0
    return 1.0 / (60.0 + rank)


def clipped(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def rank_hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def load_balanced_manifest(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    output: dict[tuple[str, str, str], dict[str, Any]] = {}
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames is None:
            raise ValueError(f'empty manifest: {path}')
        for row in reader:
            key = (row['surface'], row['budget'], row['query_id'])
            output[key] = {
                'family_balanced_fold5': int(row['family_balanced_fold5']),
                'family_balanced_fold_split': row['family_balanced_fold_split'],
            }
    return output


def policy_specs() -> list[PolicySpec]:
    specs = [
        PolicySpec('rrf', 'Stored B800 RRF score.', {'rrf': 1.0}),
        PolicySpec('m6e_only_rank', 'M6E k=60 reciprocal-rank score.', {'m6e': 1.0}),
        PolicySpec('best_profile_rank', 'Best profile k=60 reciprocal-rank score.', {'best': 1.0}),
        PolicySpec('profile_1_1_1', 'Equal profile rank fusion.', {'m6e': 1.0, 'm7f': 1.0, 'm7i': 1.0}),
        PolicySpec('profile_2_1_1', 'M6E-heavy profile rank fusion.', {'m6e': 2.0, 'm7f': 1.0, 'm7i': 1.0}),
        PolicySpec('profile_3_1_1', 'Strong M6E-heavy profile rank fusion.', {'m6e': 3.0, 'm7f': 1.0, 'm7i': 1.0}),
        PolicySpec('profile_1_2_1', 'M7F-heavy profile rank fusion.', {'m6e': 1.0, 'm7f': 2.0, 'm7i': 1.0}),
        PolicySpec('profile_1_1_2', 'M7I-heavy profile rank fusion.', {'m6e': 1.0, 'm7f': 1.0, 'm7i': 2.0}),
        PolicySpec('profile_2_2_1', 'M6E/M7F-heavy profile rank fusion.', {'m6e': 2.0, 'm7f': 2.0, 'm7i': 1.0}),
        PolicySpec('profile_2_1_2', 'M6E/M7I-heavy profile rank fusion.', {'m6e': 2.0, 'm7f': 1.0, 'm7i': 2.0}),
        PolicySpec('profile_1_2_2', 'Expansion-heavy profile rank fusion.', {'m6e': 1.0, 'm7f': 2.0, 'm7i': 2.0}),
        PolicySpec('profile_1_3_1', 'Strong M7F-heavy profile rank fusion.', {'m6e': 1.0, 'm7f': 3.0, 'm7i': 1.0}),
        PolicySpec('profile_1_1_3', 'Strong M7I-heavy profile rank fusion.', {'m6e': 1.0, 'm7f': 1.0, 'm7i': 3.0}),
        PolicySpec('rrf_m6e_025', 'RRF plus light M6E rank calibration.', {'rrf': 1.0, 'm6e': 0.25}),
        PolicySpec('rrf_m6e_050', 'RRF plus medium M6E rank calibration.', {'rrf': 1.0, 'm6e': 0.50}),
        PolicySpec('rrf_m6e_100', 'RRF plus strong M6E rank calibration.', {'rrf': 1.0, 'm6e': 1.00}),
        PolicySpec('rrf_expansion_025', 'RRF plus light M7F/M7I rank calibration.', {'rrf': 1.0, 'm7f': 0.25, 'm7i': 0.25}),
        PolicySpec('rrf_expansion_050', 'RRF plus medium M7F/M7I rank calibration.', {'rrf': 1.0, 'm7f': 0.50, 'm7i': 0.50}),
        PolicySpec('rrf_support_1', 'RRF plus small multi-profile support bonus.', {'rrf': 1.0, 'support001': 1.0}),
        PolicySpec('rrf_support_2', 'RRF plus larger multi-profile support bonus.', {'rrf': 1.0, 'support001': 2.0}),
        PolicySpec('rrf_anchor100_1', 'RRF plus small M6E-top100 retention bonus.', {'rrf': 1.0, 'anchor100001': 1.0}),
        PolicySpec('rrf_anchor100_2', 'RRF plus larger M6E-top100 retention bonus.', {'rrf': 1.0, 'anchor100001': 2.0}),
        PolicySpec('rrf_scorez_025', 'RRF plus light per-profile z-score calibration.', {'rrf': 1.0, 'scorez001': 0.25}),
        PolicySpec('rrf_scorez_050', 'RRF plus medium per-profile z-score calibration.', {'rrf': 1.0, 'scorez001': 0.50}),
        PolicySpec('rrf_scorez_100', 'RRF plus strong per-profile z-score calibration.', {'rrf': 1.0, 'scorez001': 1.00}),
        PolicySpec(
            'rrf_m6e050_scorez050',
            'RRF plus medium M6E rank and z-score calibration.',
            {'rrf': 1.0, 'm6e': 0.50, 'scorez001': 0.50},
        ),
        PolicySpec(
            'rrf_m6e050_support1',
            'RRF plus medium M6E rank and support calibration.',
            {'rrf': 1.0, 'm6e': 0.50, 'support001': 1.0},
        ),
    ]
    names = [spec.name for spec in specs]
    if len(names) != len(set(names)):
        raise ValueError('duplicate policy names')
    return specs


def candidate_components(row: dict[str, str]) -> dict[str, float]:
    score_z_sum = 0.0
    for profile in DEFAULT_PROFILES:
        score_z_sum += clipped(parse_float(row.get(f'{profile}_score_z'), 0.0), -10.0, 10.0)
    support_count = parse_optional_int(row.get('profile_support_count')) or 0
    return {
        'rrf': parse_float(row.get('rrf_score')),
        'best': k60(row.get('best_rank')),
        'm6e': k60(row.get('m6e_rank')),
        'm7f': k60(row.get('m7f_rank')),
        'm7i': k60(row.get('m7i_rank')),
        'support001': max(0, support_count - 1) * 0.001,
        'anchor100001': 0.001 if parse_bool(row.get('m6e_in_top100')) else 0.0,
        'scorez001': clipped(score_z_sum, -20.0, 20.0) * 0.001,
    }


def score_policy(components: dict[str, float], spec: PolicySpec) -> float:
    return sum(float(weight) * components.get(name, 0.0) for name, weight in spec.weights.items())


def new_stats(ks: Sequence[int]) -> dict[str, Any]:
    stats: dict[str, Any] = {
        'baseline_rank_count': 0,
        'baseline_rank_sum': 0.0,
        'candidate_rank_count': 0,
        'candidate_rank_sum': 0.0,
        'queries': 0,
    }
    for k in ks:
        stats[f'baseline_hit_count@{k}'] = 0
        stats[f'candidate_hit_count@{k}'] = 0
        stats[f'gain@{k}'] = 0
        stats[f'loss@{k}'] = 0
    return stats


def add_rank_stats(
    stats: dict[str, Any],
    *,
    baseline_rank: int | None,
    candidate_rank: int | None,
    ks: Sequence[int],
) -> None:
    stats['queries'] += 1
    if baseline_rank is not None:
        stats['baseline_rank_count'] += 1
        stats['baseline_rank_sum'] += float(baseline_rank)
    if candidate_rank is not None:
        stats['candidate_rank_count'] += 1
        stats['candidate_rank_sum'] += float(candidate_rank)
    for k in ks:
        baseline_hit = rank_hit(baseline_rank, k)
        candidate_hit = rank_hit(candidate_rank, k)
        stats[f'baseline_hit_count@{k}'] += int(baseline_hit)
        stats[f'candidate_hit_count@{k}'] += int(candidate_hit)
        stats[f'gain@{k}'] += int(candidate_hit and not baseline_hit)
        stats[f'loss@{k}'] += int(baseline_hit and not candidate_hit)


def subtract_stats(left: dict[str, Any], right: dict[str, Any], ks: Sequence[int]) -> dict[str, Any]:
    output = new_stats(ks)
    for key in output:
        output[key] = left.get(key, 0) - right.get(key, 0)
    return output


def stats_to_metrics(stats: dict[str, Any], ks: Sequence[int], loss_penalty: float) -> dict[str, Any]:
    queries = max(1, int(stats['queries']))
    row: dict[str, Any] = {
        'queries': int(stats['queries']),
        'baseline_first_positive_rank_mean': (
            float(stats['baseline_rank_sum']) / int(stats['baseline_rank_count'])
            if int(stats['baseline_rank_count']) > 0
            else 0.0
        ),
        'candidate_first_positive_rank_mean': (
            float(stats['candidate_rank_sum']) / int(stats['candidate_rank_count'])
            if int(stats['candidate_rank_count']) > 0
            else 0.0
        ),
    }
    for k in ks:
        baseline_count = int(stats[f'baseline_hit_count@{k}'])
        candidate_count = int(stats[f'candidate_hit_count@{k}'])
        gain = int(stats[f'gain@{k}'])
        loss = int(stats[f'loss@{k}'])
        row[f'baseline_hit@{k}'] = baseline_count / queries
        row[f'candidate_hit@{k}'] = candidate_count / queries
        row[f'delta_hit@{k}'] = (candidate_count - baseline_count) / queries
        row[f'gain@{k}'] = gain
        row[f'loss@{k}'] = loss
        row[f'net@{k}'] = gain - loss
        row[f'loss_rate@{k}'] = loss / queries
    if 100 in ks:
        objective = float(row['candidate_hit@100'])
        if 50 in ks:
            objective += 0.25 * float(row['candidate_hit@50'])
        if 20 in ks:
            objective += 0.10 * float(row['candidate_hit@20'])
        objective -= float(loss_penalty) * float(row['loss_rate@100'])
        row['selection_objective'] = objective
    else:
        max_k = max(ks)
        row['selection_objective'] = float(row[f'candidate_hit@{max_k}'])
    return row


CandidateRecord = tuple[dict[str, float], float, int, bool]


def build_query_candidates(query_rows: Sequence[dict[str, str]]) -> list[CandidateRecord]:
    records: list[CandidateRecord] = []
    for row in query_rows:
        components = candidate_components(row)
        rrf_score = parse_float(row.get('rrf_score'))
        candidate_order = parse_optional_int(row.get('candidate_order_rank')) or 1_000_000
        label = parse_bool(row.get('label'))
        records.append((components, rrf_score, candidate_order, label))
    return records


def first_positive_rank_for_policy(
    query_candidates: Sequence[CandidateRecord],
    spec: PolicySpec,
) -> int | None:
    scored: list[tuple[float, float, int, bool]] = []
    best_positive_key: tuple[float, float, int] | None = None
    for components, rrf_score, candidate_order, label in query_candidates:
        score = score_policy(components, spec)
        key = (score, rrf_score, -candidate_order)
        scored.append((score, rrf_score, candidate_order, label))
        if label:
            if best_positive_key is None or key > best_positive_key:
                best_positive_key = key
    if best_positive_key is None:
        return None
    ahead = 0
    for score, rrf_score, candidate_order, _label in scored:
        if (score, rrf_score, -candidate_order) > best_positive_key:
            ahead += 1
    return ahead + 1


def query_identity(row: dict[str, str]) -> tuple[str, str, str]:
    return row['surface'], row['budget'], row['query_id']


def iter_query_groups(path: Path) -> Iterable[list[dict[str, str]]]:
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames is None:
            raise ValueError(f'empty feature table: {path}')
        current_key: tuple[str, str, str] | None = None
        current_rows: list[dict[str, str]] = []
        for row in reader:
            key = query_identity(row)
            if current_key is not None and key != current_key:
                yield current_rows
                current_rows = []
            current_key = key
            current_rows.append(row)
        if current_rows:
            yield current_rows


def update_all_groups(
    *,
    stats_all: dict[tuple[str, str, str], dict[str, Any]],
    stats_split: dict[tuple[str, str, str, str], dict[str, Any]],
    stats_fold: dict[tuple[str, str, int, str], dict[str, Any]],
    stats_family: dict[tuple[str, str, str, str], dict[str, Any]],
    surface: str,
    budget: str,
    split: str,
    fold: int,
    family: str,
    policy: str,
    baseline_rank: int | None,
    candidate_rank: int | None,
    ks: Sequence[int],
) -> None:
    add_rank_stats(
        stats_all.setdefault((surface, budget, policy), new_stats(ks)),
        baseline_rank=baseline_rank,
        candidate_rank=candidate_rank,
        ks=ks,
    )
    add_rank_stats(
        stats_split.setdefault((surface, budget, split, policy), new_stats(ks)),
        baseline_rank=baseline_rank,
        candidate_rank=candidate_rank,
        ks=ks,
    )
    add_rank_stats(
        stats_fold.setdefault((surface, budget, fold, policy), new_stats(ks)),
        baseline_rank=baseline_rank,
        candidate_rank=candidate_rank,
        ks=ks,
    )
    add_rank_stats(
        stats_family.setdefault((surface, budget, family, policy), new_stats(ks)),
        baseline_rank=baseline_rank,
        candidate_rank=candidate_rank,
        ks=ks,
    )


def best_policy(
    policy_names: Sequence[str],
    stats_by_policy: dict[str, dict[str, Any]],
    ks: Sequence[int],
    loss_penalty: float,
) -> tuple[str, dict[str, Any]]:
    rows = []
    for name in policy_names:
        stats = stats_by_policy.get(name)
        if stats is None or int(stats['queries']) <= 0:
            continue
        metrics = stats_to_metrics(stats, ks, loss_penalty)
        rows.append((name, metrics))
    if not rows:
        raise ValueError('no policy stats available for selection')
    return sorted(
        rows,
        key=lambda item: (
            -float(item[1]['selection_objective']),
            -float(item[1].get('candidate_hit@100', 0.0)),
            int(item[1].get('loss@100', 0)),
            item[0],
        ),
    )[0]


def policy_summary_rows(
    *,
    stats_all: dict[tuple[str, str, str], dict[str, Any]],
    stats_split: dict[tuple[str, str, str, str], dict[str, Any]],
    stats_fold: dict[tuple[str, str, int, str], dict[str, Any]],
    descriptions: dict[str, str],
    ks: Sequence[int],
    loss_penalty: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (surface, budget, policy), stats in sorted(stats_all.items()):
        rows.append(
            {
                'surface': surface,
                'budget': budget,
                'group_scheme': 'all',
                'group': 'all',
                'policy': policy,
                'description': descriptions.get(policy, ''),
                **stats_to_metrics(stats, ks, loss_penalty),
            },
        )
    for (surface, budget, split, policy), stats in sorted(stats_split.items()):
        rows.append(
            {
                'surface': surface,
                'budget': budget,
                'group_scheme': 'query_hash_split',
                'group': split,
                'policy': policy,
                'description': descriptions.get(policy, ''),
                **stats_to_metrics(stats, ks, loss_penalty),
            },
        )
    for (surface, budget, fold, policy), stats in sorted(stats_fold.items()):
        rows.append(
            {
                'surface': surface,
                'budget': budget,
                'group_scheme': 'family_balanced_fold5',
                'group': f'fold{fold}',
                'policy': policy,
                'description': descriptions.get(policy, ''),
                **stats_to_metrics(stats, ks, loss_penalty),
            },
        )
    return rows


def build_selection_rows(
    *,
    stats_all: dict[tuple[str, str, str], dict[str, Any]],
    stats_split: dict[tuple[str, str, str, str], dict[str, Any]],
    stats_fold: dict[tuple[str, str, int, str], dict[str, Any]],
    policy_names: Sequence[str],
    ks: Sequence[int],
    loss_penalty: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    surfaces_budgets = sorted({(surface, budget) for surface, budget, _policy in stats_all})
    for surface, budget in surfaces_budgets:
        train_stats_by_policy = {
            policy: stats_split[(surface, budget, 'train', policy)]
            for policy in policy_names
            if (surface, budget, 'train', policy) in stats_split
        }
        if not train_stats_by_policy:
            continue
        selected_policy, selected_metrics = best_policy(
            policy_names,
            train_stats_by_policy,
            ks,
            loss_penalty,
        )
        for eval_group in ('train', 'val', 'test'):
            eval_stats = stats_split.get((surface, budget, eval_group, selected_policy))
            if eval_stats is None:
                continue
            rows.append(
                {
                    'scheme': 'query_hash_train_select',
                    'surface': surface,
                    'budget': budget,
                    'selector_group': 'train',
                    'eval_group': eval_group,
                    'selected_policy': selected_policy,
                    'selector_objective': selected_metrics['selection_objective'],
                    **stats_to_metrics(eval_stats, ks, loss_penalty),
                },
            )
        all_stats = stats_all.get((surface, budget, selected_policy))
        if all_stats is not None:
            rows.append(
                {
                    'scheme': 'query_hash_train_select',
                    'surface': surface,
                    'budget': budget,
                    'selector_group': 'train',
                    'eval_group': 'all',
                    'selected_policy': selected_policy,
                    'selector_objective': selected_metrics['selection_objective'],
                    **stats_to_metrics(all_stats, ks, loss_penalty),
                },
            )

        for fold in range(5):
            fold_stats_by_policy = {}
            for policy in policy_names:
                all_policy_stats = stats_all.get((surface, budget, policy))
                heldout_stats = stats_fold.get((surface, budget, fold, policy))
                if all_policy_stats is None or heldout_stats is None:
                    continue
                fold_stats_by_policy[policy] = subtract_stats(all_policy_stats, heldout_stats, ks)
            if not fold_stats_by_policy:
                continue
            if not any(int(stats['queries']) > 0 for stats in fold_stats_by_policy.values()):
                continue
            selected_policy, selected_metrics = best_policy(
                policy_names,
                fold_stats_by_policy,
                ks,
                loss_penalty,
            )
            eval_stats = stats_fold.get((surface, budget, fold, selected_policy))
            if eval_stats is None:
                continue
            rows.append(
                {
                    'scheme': 'family_fold5_leave_one_out',
                    'surface': surface,
                    'budget': budget,
                    'selector_group': f'not_fold{fold}',
                    'eval_group': f'fold{fold}',
                    'selected_policy': selected_policy,
                    'selector_objective': selected_metrics['selection_objective'],
                    **stats_to_metrics(eval_stats, ks, loss_penalty),
                },
            )
    return rows


def build_family_rows(
    *,
    stats_family: dict[tuple[str, str, str, str], dict[str, Any]],
    selected_policies: set[str],
    ks: Sequence[int],
    loss_penalty: float,
    min_queries: int = 20,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    wanted = {'baseline_m6e', 'rrf'} | set(selected_policies)
    for (surface, budget, family, policy), stats in sorted(stats_family.items()):
        if policy not in wanted or int(stats['queries']) < min_queries:
            continue
        rows.append(
            {
                'surface': surface,
                'budget': budget,
                'family': family,
                'policy': policy,
                **stats_to_metrics(stats, ks, loss_penalty),
            },
        )
    return rows


def main() -> int:
    args = parse_args()
    ks = parse_ks(str(args.ks))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_balanced_manifest(args.balanced_query_manifest)
    specs = policy_specs()
    policy_names = ['baseline_m6e'] + [spec.name for spec in specs]
    descriptions = {
        'baseline_m6e': 'Full-corpus M6E baseline target from R2 per-query profiles.',
        **{spec.name: spec.description for spec in specs},
    }

    stats_all: dict[tuple[str, str, str], dict[str, Any]] = {}
    stats_split: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    stats_fold: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    stats_family: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    query_count = 0
    row_count = 0

    for query_rows in iter_query_groups(args.feature_table):
        first_row = query_rows[0]
        surface, budget, query_id = query_identity(first_row)
        manifest_row = manifest.get((surface, budget, query_id))
        if manifest_row is None:
            raise KeyError(f'missing balanced manifest row: {(surface, budget, query_id)}')
        split = first_row['query_hash_split']
        family = first_row['family_audit_only']
        fold = int(manifest_row['family_balanced_fold5'])
        baseline_rank = parse_optional_int(first_row.get('query_m6e_first_positive_rank_target'))
        policy_ranks: dict[str, int | None] = {'baseline_m6e': baseline_rank}
        query_candidates = build_query_candidates(query_rows)
        for spec in specs:
            policy_ranks[spec.name] = first_positive_rank_for_policy(query_candidates, spec)
        for policy in policy_names:
            update_all_groups(
                stats_all=stats_all,
                stats_split=stats_split,
                stats_fold=stats_fold,
                stats_family=stats_family,
                surface=surface,
                budget=budget,
                split=split,
                fold=fold,
                family=family,
                policy=policy,
                baseline_rank=baseline_rank,
                candidate_rank=policy_ranks[policy],
                ks=ks,
            )
        query_count += 1
        row_count += len(query_rows)

    summary_rows = policy_summary_rows(
        stats_all=stats_all,
        stats_split=stats_split,
        stats_fold=stats_fold,
        descriptions=descriptions,
        ks=ks,
        loss_penalty=float(args.loss_penalty),
    )
    selection_rows = build_selection_rows(
        stats_all=stats_all,
        stats_split=stats_split,
        stats_fold=stats_fold,
        policy_names=policy_names,
        ks=ks,
        loss_penalty=float(args.loss_penalty),
    )
    selected_policies = {str(row['selected_policy']) for row in selection_rows}
    family_rows = build_family_rows(
        stats_family=stats_family,
        selected_policies=selected_policies,
        ks=ks,
        loss_penalty=float(args.loss_penalty),
    )

    metric_columns = [
        'queries',
        'baseline_first_positive_rank_mean',
        'candidate_first_positive_rank_mean',
    ]
    for k in ks:
        metric_columns.extend(
            [
                f'baseline_hit@{k}',
                f'candidate_hit@{k}',
                f'delta_hit@{k}',
                f'gain@{k}',
                f'loss@{k}',
                f'net@{k}',
                f'loss_rate@{k}',
            ],
        )
    metric_columns.append('selection_objective')

    policy_columns = [
        'surface',
        'budget',
        'group_scheme',
        'group',
        'policy',
        'description',
        *metric_columns,
    ]
    selection_columns = [
        'scheme',
        'surface',
        'budget',
        'selector_group',
        'eval_group',
        'selected_policy',
        'selector_objective',
        *metric_columns,
    ]
    family_columns = ['surface', 'budget', 'family', 'policy', *metric_columns]
    write_tsv(args.output_dir / 'calibrated_fusion_policy_summary.tsv', summary_rows, policy_columns)
    write_tsv(args.output_dir / 'calibrated_fusion_selection.tsv', selection_rows, selection_columns)
    write_tsv(args.output_dir / 'calibrated_fusion_family_summary.tsv', family_rows, family_columns)

    all_display = [
        row
        for row in summary_rows
        if row['group_scheme'] == 'all' and row['policy'] in {'baseline_m6e', 'rrf', *selected_policies}
    ]
    all_display = sorted(
        all_display,
        key=lambda row: (
            str(row['surface']),
            str(row['budget']),
            -float(row.get('selection_objective', 0.0)),
            str(row['policy']),
        ),
    )

    summary = {
        'balanced_query_manifest': str(args.balanced_query_manifest),
        'feature_table': str(args.feature_table),
        'ks': ks,
        'loss_penalty': float(args.loss_penalty),
        'policies': [{'name': name, 'description': descriptions[name]} for name in policy_names],
        'queries': query_count,
        'candidate_rows': row_count,
        'schema_version': 1,
        'selected_policies': sorted(selected_policies),
        'policy_summary_tsv': str(args.output_dir / 'calibrated_fusion_policy_summary.tsv'),
        'selection_tsv': str(args.output_dir / 'calibrated_fusion_selection.tsv'),
        'family_summary_tsv': str(args.output_dir / 'calibrated_fusion_family_summary.tsv'),
    }
    summary_path = args.output_dir / 'calibrated_fusion_smoke_summary.json'
    write_json(summary_path, summary)

    md_lines = [
        '# QA M7 Stage2 B8c Calibrated Fusion Smoke',
        '',
        'No training was performed. Policies use only rank/RRF/score/support features.',
        '',
        f'feature_table = `{args.feature_table}`',
        f'balanced_manifest = `{args.balanced_query_manifest}`',
        f'queries = {query_count}',
        f'candidate_rows = {row_count}',
        '',
        '## Selected Policies',
        '',
        '| scheme | surface | budget | selector | eval | policy | delta@20 | delta@50 | delta@100 | loss@100 |',
        '| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for row in selection_rows:
        if row['scheme'] == 'query_hash_train_select' or row['eval_group'] in {'fold0', 'fold1', 'fold2', 'fold3', 'fold4'}:
            md_lines.append(
                '| '
                + ' | '.join(
                    [
                        str(row['scheme']),
                        str(row['surface']),
                        str(row['budget']),
                        str(row['selector_group']),
                        str(row['eval_group']),
                        str(row['selected_policy']),
                        f'{float(row.get("delta_hit@20", 0.0)):+.6f}',
                        f'{float(row.get("delta_hit@50", 0.0)):+.6f}',
                        f'{float(row.get("delta_hit@100", 0.0)):+.6f}',
                        str(row.get('loss@100', '')),
                    ],
                )
                + ' |',
            )
    md_lines.extend(
        [
            '',
            '## All-Surface Comparison',
            '',
            '| surface | budget | policy | hit@20 | hit@50 | hit@100 | delta@100 | gain@100 | loss@100 |',
            '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in all_display:
        md_lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    str(row['budget']),
                    str(row['policy']),
                    f'{float(row.get("candidate_hit@20", 0.0)):.6f}',
                    f'{float(row.get("candidate_hit@50", 0.0)):.6f}',
                    f'{float(row.get("candidate_hit@100", 0.0)):.6f}',
                    f'{float(row.get("delta_hit@100", 0.0)):+.6f}',
                    str(row.get('gain@100', '')),
                    str(row.get('loss@100', '')),
                ],
            )
            + ' |',
        )
    (args.output_dir / 'calibrated_fusion_smoke_summary.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )

    print(
        json.dumps(
            {
                'candidate_rows': row_count,
                'queries': query_count,
                'selected_policies': sorted(selected_policies),
                'summary': str(summary_path),
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
