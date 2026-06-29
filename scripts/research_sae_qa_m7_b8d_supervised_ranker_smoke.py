#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence, TextIO


DEFAULT_KS = (20, 50, 100)
DEFAULT_PROFILES = ('m6e', 'm7f', 'm7i')
DEFAULT_ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0)


@dataclass
class LinearRanker:
    name: str
    weights: dict[str, float] = field(default_factory=dict)
    grad_sq: dict[str, float] = field(default_factory=dict)
    updates: int = 0

    def score(self, features: dict[str, float]) -> float:
        return sum(self.weights.get(name, 0.0) * value for name, value in features.items())

    def update_pair(
        self,
        positive: dict[str, float],
        negative: dict[str, float],
        *,
        lr: float,
        l2: float,
        weight: float,
    ) -> None:
        diff: dict[str, float] = {}
        for key, value in positive.items():
            if value:
                diff[key] = diff.get(key, 0.0) + value
        for key, value in negative.items():
            if value:
                diff[key] = diff.get(key, 0.0) - value
        margin = sum(self.weights.get(key, 0.0) * value for key, value in diff.items())
        if margin > 50.0:
            coeff = 0.0
        elif margin < -50.0:
            coeff = weight
        else:
            coeff = weight / (1.0 + math.exp(margin))
        if coeff <= 0.0:
            return
        for key, value in diff.items():
            if value == 0.0:
                continue
            grad = coeff * value - l2 * self.weights.get(key, 0.0)
            self.grad_sq[key] = self.grad_sq.get(key, 0.0) + grad * grad
            step = lr / math.sqrt(self.grad_sq[key] + 1e-8)
            self.weights[key] = self.weights.get(key, 0.0) + step * grad
        self.updates += 1


CandidateRecord = dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'QA M7 Stage2 B8d1 supervised ranker smoke. Streams the B8 feature '
            'table, trains lightweight pairwise linear rankers on query-hash train, '
            'and evaluates against RRF without touching checkpoints.'
        ),
    )
    parser.add_argument('--feature-table', type=Path, required=True)
    parser.add_argument('--balanced-query-manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--l2', type=float, default=1e-5)
    parser.add_argument('--negatives-per-positive', type=int, default=32)
    parser.add_argument('--ks', default=','.join(str(k) for k in DEFAULT_KS))
    parser.add_argument('--blend-alphas', default=','.join(str(value) for value in DEFAULT_ALPHAS))
    parser.add_argument('--loss-penalty', type=float, default=0.10)
    parser.add_argument('--noharm-train-weight', type=float, default=1.25)
    parser.add_argument('--progress-queries', type=int, default=2000)
    return parser.parse_args()


def parse_ks(raw: str) -> list[int]:
    values = [int(part) for part in raw.split(',') if part.strip()]
    if not values:
        raise ValueError('no --ks values provided')
    if any(value <= 0 for value in values):
        raise ValueError(f'ks must be positive: {values}')
    return sorted(set(values))


def parse_floats(raw: str) -> list[float]:
    values = [float(part) for part in raw.split(',') if part.strip()]
    if not values:
        raise ValueError('no float values provided')
    return sorted(set(values))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def format_value(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.8g}'
    return str(value)


def write_tsv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(format_value(row.get(column)) for column in columns) + '\n')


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


def clipped(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def reciprocal_rank(value: Any, *, offset: float = 60.0, scale: float = 100.0) -> float:
    rank = parse_optional_int(value)
    if rank is None or rank <= 0:
        return 0.0
    return scale / (offset + float(rank))


def rank_hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def load_balanced_manifest(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    output: dict[tuple[str, str, str], dict[str, Any]] = {}
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames is None:
            raise ValueError(f'empty manifest: {path}')
        for row in reader:
            output[(row['surface'], row['budget'], row['query_id'])] = {
                'family_balanced_fold5': int(row['family_balanced_fold5']),
                'family_balanced_fold_split': row['family_balanced_fold_split'],
            }
    return output


def numeric_features(row: dict[str, str]) -> dict[str, float]:
    features: dict[str, float] = {
        'bias': 1.0,
        'candidate_order_rr': reciprocal_rank(row.get('candidate_order_rank')),
        'rrf_rank_rr': reciprocal_rank(row.get('rrf_rank')),
        'rrf_score_x20': parse_float(row.get('rrf_score')) * 20.0,
        'best_profile_score_raw_x0p1': clipped(
            parse_float(row.get('best_profile_score_raw')) * 0.1,
            -2.0,
            2.0,
        ),
        'profile_support_x0p25': (parse_optional_int(row.get('profile_support_count')) or 0) * 0.25,
        'best_rank_rr': reciprocal_rank(row.get('best_rank')),
        'm6e_rank_minus_best_x0p001': clipped(
            parse_float(row.get('m6e_rank_minus_best_rank')) * 0.001,
            -2.0,
            2.0,
        ),
        'm6e_in_top100': 1.0 if parse_bool(row.get('m6e_in_top100')) else 0.0,
        'rrf_in_top20': 1.0 if parse_bool(row.get('rrf_in_top20')) else 0.0,
        'rrf_in_top50': 1.0 if parse_bool(row.get('rrf_in_top50')) else 0.0,
        'rrf_in_top100': 1.0 if parse_bool(row.get('rrf_in_top100')) else 0.0,
    }
    for profile in DEFAULT_PROFILES:
        features[f'{profile}_rank_rr'] = reciprocal_rank(row.get(f'{profile}_rank'))
        features[f'{profile}_rank_pct_inv'] = 1.0 - clipped(
            parse_float(row.get(f'{profile}_rank_pct'), 1.0),
            0.0,
            1.0,
        )
        features[f'{profile}_score_z_x0p1'] = clipped(
            parse_float(row.get(f'{profile}_score_z')) * 0.1,
            -2.0,
            2.0,
        )
        features[f'{profile}_score_x0p1'] = clipped(
            parse_float(row.get(f'{profile}_score')) * 0.1,
            -2.0,
            2.0,
        )
        features[f'{profile}_in_top20'] = 1.0 if parse_bool(row.get(f'{profile}_in_top20')) else 0.0
        features[f'{profile}_in_top100'] = 1.0 if parse_bool(row.get(f'{profile}_in_top100')) else 0.0
    best_rank_profile = row.get('best_rank_profile') or 'missing'
    best_score_profile = row.get('best_score_z_profile') or 'missing'
    for value in (*DEFAULT_PROFILES, 'missing'):
        features[f'best_rank_profile={value}'] = 1.0 if best_rank_profile == value else 0.0
        features[f'best_score_z_profile={value}'] = 1.0 if best_score_profile == value else 0.0
    return features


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


def build_query_records(query_rows: Sequence[dict[str, str]]) -> list[CandidateRecord]:
    records: list[CandidateRecord] = []
    for row in query_rows:
        records.append(
            {
                'candidate_order': parse_optional_int(row.get('candidate_order_rank')) or 1_000_000,
                'features': numeric_features(row),
                'label': parse_bool(row.get('label')),
                'rrf_score': parse_float(row.get('rrf_score')),
            },
        )
    return records


def first_positive_rank_by_scores(
    records: Sequence[CandidateRecord],
    scores: Sequence[float],
) -> int | None:
    best_positive: tuple[float, float, int] | None = None
    sortable: list[tuple[float, float, int]] = []
    for record, score in zip(records, scores):
        key = (float(score), float(record['rrf_score']), -int(record['candidate_order']))
        sortable.append(key)
        if bool(record['label']):
            if best_positive is None or key > best_positive:
                best_positive = key
    if best_positive is None:
        return None
    return sum(1 for key in sortable if key > best_positive) + 1


def first_positive_rank_rrf(records: Sequence[CandidateRecord]) -> int | None:
    return first_positive_rank_by_scores(records, [float(record['rrf_score']) for record in records])


def train_query(
    model: LinearRanker,
    records: Sequence[CandidateRecord],
    *,
    lr: float,
    l2: float,
    negatives_per_positive: int,
    query_weight: float,
) -> int:
    positives = [record for record in records if bool(record['label'])]
    if not positives:
        return 0
    negatives = [record for record in records if not bool(record['label'])]
    if not negatives:
        return 0
    negatives = sorted(
        negatives,
        key=lambda record: (-float(record['rrf_score']), int(record['candidate_order'])),
    )[:negatives_per_positive]
    updates = 0
    for positive in positives:
        for negative in negatives:
            model.update_pair(
                positive['features'],
                negative['features'],
                lr=lr,
                l2=l2,
                weight=query_weight,
            )
            updates += 1
    return updates


def train_models(
    *,
    feature_table: Path,
    epochs: int,
    lr: float,
    l2: float,
    negatives_per_positive: int,
    noharm_train_weight: float,
    progress_queries: int,
) -> dict[str, LinearRanker]:
    models = {
        'global_pairwise': LinearRanker('global_pairwise'),
        'qa_heldout_pairwise': LinearRanker('qa_heldout_pairwise'),
        'mix_dev_fullold_pairwise': LinearRanker('mix_dev_fullold_pairwise'),
    }
    for epoch in range(1, epochs + 1):
        query_count = 0
        update_count = 0
        for query_rows in iter_query_groups(feature_table):
            first = query_rows[0]
            if first['query_hash_split'] != 'train':
                continue
            surface = first['surface']
            records = build_query_records(query_rows)
            query_weight = (
                noharm_train_weight
                if parse_bool(first.get('query_m6e_hit@100_target'))
                else 1.0
            )
            update_count += train_query(
                models['global_pairwise'],
                records,
                lr=lr,
                l2=l2,
                negatives_per_positive=negatives_per_positive,
                query_weight=query_weight,
            )
            surface_model_name = f'{surface}_pairwise'
            if surface_model_name in models:
                update_count += train_query(
                    models[surface_model_name],
                    records,
                    lr=lr,
                    l2=l2,
                    negatives_per_positive=negatives_per_positive,
                    query_weight=query_weight,
                )
            query_count += 1
            if progress_queries > 0 and query_count % progress_queries == 0:
                print(
                    json.dumps(
                        {
                            'epoch': epoch,
                            'phase': 'train',
                            'queries': query_count,
                            'updates': update_count,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
        print(
            json.dumps(
                {
                    'epoch': epoch,
                    'phase': 'train_done',
                    'queries': query_count,
                    'updates': update_count,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    return models


def model_score_z(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / max(1, len(values))
    std = math.sqrt(var)
    if std <= 1e-12:
        std = 1.0
    return [(value - mean) / std for value in values]


def policy_scores(
    *,
    records: Sequence[CandidateRecord],
    models: dict[str, LinearRanker],
    alphas: Sequence[float],
) -> dict[str, list[float]]:
    output: dict[str, list[float]] = {
        'rrf': [float(record['rrf_score']) for record in records],
    }
    for model_name, model in sorted(models.items()):
        raw = [model.score(record['features']) for record in records]
        output[model_name] = raw
        z_values = model_score_z(raw)
        for alpha in alphas:
            label = str(alpha).replace('.', 'p')
            output[f'{model_name}_rrf_blend_{label}'] = [
                float(record['rrf_score']) + float(alpha) * 0.001 * z_value
                for record, z_value in zip(records, z_values)
            ]
    return output


def new_stats(ks: Sequence[int]) -> dict[str, Any]:
    stats: dict[str, Any] = {
        'candidate_rank_count': 0,
        'candidate_rank_sum': 0.0,
        'm6e_rank_count': 0,
        'm6e_rank_sum': 0.0,
        'queries': 0,
        'rrf_rank_count': 0,
        'rrf_rank_sum': 0.0,
    }
    for k in ks:
        stats[f'm6e_hit_count@{k}'] = 0
        stats[f'rrf_hit_count@{k}'] = 0
        stats[f'candidate_hit_count@{k}'] = 0
        stats[f'gain_vs_m6e@{k}'] = 0
        stats[f'loss_vs_m6e@{k}'] = 0
        stats[f'gain_vs_rrf@{k}'] = 0
        stats[f'loss_vs_rrf@{k}'] = 0
    return stats


def add_rank_stats(
    stats: dict[str, Any],
    *,
    m6e_rank: int | None,
    rrf_rank: int | None,
    candidate_rank: int | None,
    ks: Sequence[int],
) -> None:
    stats['queries'] += 1
    if m6e_rank is not None:
        stats['m6e_rank_count'] += 1
        stats['m6e_rank_sum'] += float(m6e_rank)
    if rrf_rank is not None:
        stats['rrf_rank_count'] += 1
        stats['rrf_rank_sum'] += float(rrf_rank)
    if candidate_rank is not None:
        stats['candidate_rank_count'] += 1
        stats['candidate_rank_sum'] += float(candidate_rank)
    for k in ks:
        m6e_hit = rank_hit(m6e_rank, k)
        rrf_hit = rank_hit(rrf_rank, k)
        candidate_hit = rank_hit(candidate_rank, k)
        stats[f'm6e_hit_count@{k}'] += int(m6e_hit)
        stats[f'rrf_hit_count@{k}'] += int(rrf_hit)
        stats[f'candidate_hit_count@{k}'] += int(candidate_hit)
        stats[f'gain_vs_m6e@{k}'] += int(candidate_hit and not m6e_hit)
        stats[f'loss_vs_m6e@{k}'] += int(m6e_hit and not candidate_hit)
        stats[f'gain_vs_rrf@{k}'] += int(candidate_hit and not rrf_hit)
        stats[f'loss_vs_rrf@{k}'] += int(rrf_hit and not candidate_hit)


def subtract_stats(left: dict[str, Any], right: dict[str, Any], ks: Sequence[int]) -> dict[str, Any]:
    output = new_stats(ks)
    for key in output:
        output[key] = left.get(key, 0) - right.get(key, 0)
    return output


def stats_to_metrics(stats: dict[str, Any], ks: Sequence[int], loss_penalty: float) -> dict[str, Any]:
    queries = max(1, int(stats['queries']))
    row: dict[str, Any] = {
        'queries': int(stats['queries']),
        'm6e_first_positive_rank_mean': (
            float(stats['m6e_rank_sum']) / int(stats['m6e_rank_count'])
            if int(stats['m6e_rank_count']) > 0
            else 0.0
        ),
        'rrf_first_positive_rank_mean': (
            float(stats['rrf_rank_sum']) / int(stats['rrf_rank_count'])
            if int(stats['rrf_rank_count']) > 0
            else 0.0
        ),
        'candidate_first_positive_rank_mean': (
            float(stats['candidate_rank_sum']) / int(stats['candidate_rank_count'])
            if int(stats['candidate_rank_count']) > 0
            else 0.0
        ),
    }
    for k in ks:
        m6e_count = int(stats[f'm6e_hit_count@{k}'])
        rrf_count = int(stats[f'rrf_hit_count@{k}'])
        candidate_count = int(stats[f'candidate_hit_count@{k}'])
        gain_m6e = int(stats[f'gain_vs_m6e@{k}'])
        loss_m6e = int(stats[f'loss_vs_m6e@{k}'])
        gain_rrf = int(stats[f'gain_vs_rrf@{k}'])
        loss_rrf = int(stats[f'loss_vs_rrf@{k}'])
        row[f'm6e_hit@{k}'] = m6e_count / queries
        row[f'rrf_hit@{k}'] = rrf_count / queries
        row[f'candidate_hit@{k}'] = candidate_count / queries
        row[f'delta_vs_m6e@{k}'] = (candidate_count - m6e_count) / queries
        row[f'delta_vs_rrf@{k}'] = (candidate_count - rrf_count) / queries
        row[f'gain_vs_m6e@{k}'] = gain_m6e
        row[f'loss_vs_m6e@{k}'] = loss_m6e
        row[f'net_vs_m6e@{k}'] = gain_m6e - loss_m6e
        row[f'gain_vs_rrf@{k}'] = gain_rrf
        row[f'loss_vs_rrf@{k}'] = loss_rrf
        row[f'net_vs_rrf@{k}'] = gain_rrf - loss_rrf
        row[f'loss_rate_vs_m6e@{k}'] = loss_m6e / queries
        row[f'loss_rate_vs_rrf@{k}'] = loss_rrf / queries
    if 100 in ks:
        objective = float(row['candidate_hit@100'])
        if 50 in ks:
            objective += 0.25 * float(row['candidate_hit@50'])
        if 20 in ks:
            objective += 0.10 * float(row['candidate_hit@20'])
        objective -= float(loss_penalty) * float(row['loss_rate_vs_rrf@100'])
        row['selection_objective'] = objective
    else:
        max_k = max(ks)
        row['selection_objective'] = float(row[f'candidate_hit@{max_k}'])
    return row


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
    m6e_rank: int | None,
    rrf_rank: int | None,
    candidate_rank: int | None,
    ks: Sequence[int],
) -> None:
    for stats in (
        stats_all.setdefault((surface, budget, policy), new_stats(ks)),
        stats_split.setdefault((surface, budget, split, policy), new_stats(ks)),
        stats_fold.setdefault((surface, budget, fold, policy), new_stats(ks)),
        stats_family.setdefault((surface, budget, family, policy), new_stats(ks)),
    ):
        add_rank_stats(
            stats,
            m6e_rank=m6e_rank,
            rrf_rank=rrf_rank,
            candidate_rank=candidate_rank,
            ks=ks,
        )


def evaluate_models(
    *,
    feature_table: Path,
    manifest: dict[tuple[str, str, str], dict[str, Any]],
    models: dict[str, LinearRanker],
    alphas: Sequence[float],
    ks: Sequence[int],
    progress_queries: int,
) -> tuple[
    dict[tuple[str, str, str], dict[str, Any]],
    dict[tuple[str, str, str, str], dict[str, Any]],
    dict[tuple[str, str, int, str], dict[str, Any]],
    dict[tuple[str, str, str, str], dict[str, Any]],
    int,
    int,
]:
    stats_all: dict[tuple[str, str, str], dict[str, Any]] = {}
    stats_split: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    stats_fold: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    stats_family: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    query_count = 0
    row_count = 0
    for query_rows in iter_query_groups(feature_table):
        first = query_rows[0]
        surface, budget, query_id = query_identity(first)
        manifest_row = manifest.get((surface, budget, query_id))
        if manifest_row is None:
            raise KeyError(f'missing balanced manifest row: {(surface, budget, query_id)}')
        split = first['query_hash_split']
        family = first['family_audit_only']
        fold = int(manifest_row['family_balanced_fold5'])
        m6e_rank = parse_optional_int(first.get('query_m6e_first_positive_rank_target'))
        records = build_query_records(query_rows)
        rrf_rank = first_positive_rank_rrf(records)
        scores_by_policy = policy_scores(records=records, models=models, alphas=alphas)
        for policy, scores in scores_by_policy.items():
            candidate_rank = first_positive_rank_by_scores(records, scores)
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
                m6e_rank=m6e_rank,
                rrf_rank=rrf_rank,
                candidate_rank=candidate_rank,
                ks=ks,
            )
        query_count += 1
        row_count += len(query_rows)
        if progress_queries > 0 and query_count % progress_queries == 0:
            print(
                json.dumps(
                    {
                        'phase': 'eval',
                        'queries': query_count,
                        'rows': row_count,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    return stats_all, stats_split, stats_fold, stats_family, query_count, row_count


def policy_summary_rows(
    *,
    stats_all: dict[tuple[str, str, str], dict[str, Any]],
    stats_split: dict[tuple[str, str, str, str], dict[str, Any]],
    stats_fold: dict[tuple[str, str, int, str], dict[str, Any]],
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
                **stats_to_metrics(stats, ks, loss_penalty),
            },
        )
    return rows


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
            int(item[1].get('loss_vs_rrf@100', 0)),
            item[0],
        ),
    )[0]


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
    wanted = {'rrf'} | set(selected_policies)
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


def model_weight_rows(models: dict[str, LinearRanker]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_name, model in sorted(models.items()):
        for feature, weight in sorted(
            model.weights.items(),
            key=lambda item: (-abs(item[1]), item[0]),
        ):
            rows.append(
                {
                    'model': model_name,
                    'feature': feature,
                    'weight': weight,
                    'abs_weight': abs(weight),
                    'updates': model.updates,
                },
            )
    return rows


def metric_columns(ks: Sequence[int]) -> list[str]:
    columns = [
        'queries',
        'm6e_first_positive_rank_mean',
        'rrf_first_positive_rank_mean',
        'candidate_first_positive_rank_mean',
    ]
    for k in ks:
        columns.extend(
            [
                f'm6e_hit@{k}',
                f'rrf_hit@{k}',
                f'candidate_hit@{k}',
                f'delta_vs_m6e@{k}',
                f'delta_vs_rrf@{k}',
                f'gain_vs_m6e@{k}',
                f'loss_vs_m6e@{k}',
                f'net_vs_m6e@{k}',
                f'gain_vs_rrf@{k}',
                f'loss_vs_rrf@{k}',
                f'net_vs_rrf@{k}',
                f'loss_rate_vs_m6e@{k}',
                f'loss_rate_vs_rrf@{k}',
            ],
        )
    columns.append('selection_objective')
    return columns


def main() -> int:
    args = parse_args()
    if int(args.epochs) <= 0:
        raise ValueError('--epochs must be positive')
    if int(args.negatives_per_positive) <= 0:
        raise ValueError('--negatives-per-positive must be positive')
    ks = parse_ks(str(args.ks))
    alphas = parse_floats(str(args.blend_alphas))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_balanced_manifest(args.balanced_query_manifest)
    models = train_models(
        feature_table=args.feature_table,
        epochs=int(args.epochs),
        lr=float(args.lr),
        l2=float(args.l2),
        negatives_per_positive=int(args.negatives_per_positive),
        noharm_train_weight=float(args.noharm_train_weight),
        progress_queries=int(args.progress_queries),
    )
    (
        stats_all,
        stats_split,
        stats_fold,
        stats_family,
        query_count,
        row_count,
    ) = evaluate_models(
        feature_table=args.feature_table,
        manifest=manifest,
        models=models,
        alphas=alphas,
        ks=ks,
        progress_queries=int(args.progress_queries),
    )

    policy_names = sorted({policy for _surface, _budget, policy in stats_all})
    summary_rows = policy_summary_rows(
        stats_all=stats_all,
        stats_split=stats_split,
        stats_fold=stats_fold,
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
    weights = model_weight_rows(models)

    metric_cols = metric_columns(ks)
    write_tsv(
        args.output_dir / 'supervised_ranker_policy_summary.tsv',
        summary_rows,
        ['surface', 'budget', 'group_scheme', 'group', 'policy', *metric_cols],
    )
    write_tsv(
        args.output_dir / 'supervised_ranker_selection.tsv',
        selection_rows,
        [
            'scheme',
            'surface',
            'budget',
            'selector_group',
            'eval_group',
            'selected_policy',
            'selector_objective',
            *metric_cols,
        ],
    )
    write_tsv(
        args.output_dir / 'supervised_ranker_family_summary.tsv',
        family_rows,
        ['surface', 'budget', 'family', 'policy', *metric_cols],
    )
    write_tsv(
        args.output_dir / 'supervised_ranker_model_weights.tsv',
        weights,
        ['model', 'feature', 'weight', 'abs_weight', 'updates'],
    )

    display_rows = [
        row
        for row in summary_rows
        if row['group_scheme'] == 'all'
        and (
            row['policy'] == 'rrf'
            or row['policy'] in selected_policies
            or str(row['policy']).endswith('_rrf_blend_0p5')
        )
    ]
    display_rows = sorted(
        display_rows,
        key=lambda row: (
            str(row['surface']),
            str(row['budget']),
            -float(row.get('selection_objective', 0.0)),
            str(row['policy']),
        ),
    )

    summary = {
        'balanced_query_manifest': str(args.balanced_query_manifest),
        'blend_alphas': alphas,
        'candidate_rows': row_count,
        'epochs': int(args.epochs),
        'feature_table': str(args.feature_table),
        'ks': ks,
        'l2': float(args.l2),
        'loss_penalty': float(args.loss_penalty),
        'lr': float(args.lr),
        'models': {
            name: {
                'features': len(model.weights),
                'updates': model.updates,
            }
            for name, model in sorted(models.items())
        },
        'negatives_per_positive': int(args.negatives_per_positive),
        'noharm_train_weight': float(args.noharm_train_weight),
        'policies': policy_names,
        'queries': query_count,
        'schema_version': 1,
        'selected_policies': sorted(selected_policies),
        'policy_summary_tsv': str(args.output_dir / 'supervised_ranker_policy_summary.tsv'),
        'selection_tsv': str(args.output_dir / 'supervised_ranker_selection.tsv'),
        'family_summary_tsv': str(args.output_dir / 'supervised_ranker_family_summary.tsv'),
        'model_weights_tsv': str(args.output_dir / 'supervised_ranker_model_weights.tsv'),
    }
    summary_path = args.output_dir / 'supervised_ranker_smoke_summary.json'
    write_json(summary_path, summary)

    md_lines = [
        '# QA M7 Stage2 B8d1 Supervised Ranker Smoke',
        '',
        'Pairwise linear rankers trained on query-hash train only. No checkpoint was touched.',
        '',
        f'feature_table = `{args.feature_table}`',
        f'balanced_manifest = `{args.balanced_query_manifest}`',
        f'queries = {query_count}',
        f'candidate_rows = {row_count}',
        '',
        '## Selected Policies',
        '',
        '| scheme | surface | budget | selector | eval | policy | delta vs RRF@20 | delta vs RRF@50 | delta vs RRF@100 | loss vs RRF@100 |',
        '| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for row in selection_rows:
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
                    f'{float(row.get("delta_vs_rrf@20", 0.0)):+.6f}',
                    f'{float(row.get("delta_vs_rrf@50", 0.0)):+.6f}',
                    f'{float(row.get("delta_vs_rrf@100", 0.0)):+.6f}',
                    str(row.get('loss_vs_rrf@100', '')),
                ],
            )
            + ' |',
        )
    md_lines.extend(
        [
            '',
            '## All-Surface Comparison',
            '',
            '| surface | budget | policy | hit@20 | hit@50 | hit@100 | delta vs RRF@100 | gain vs M6E@100 | loss vs M6E@100 |',
            '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in display_rows:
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
                    f'{float(row.get("delta_vs_rrf@100", 0.0)):+.6f}',
                    str(row.get('gain_vs_m6e@100', '')),
                    str(row.get('loss_vs_m6e@100', '')),
                ],
            )
            + ' |',
        )
    (args.output_dir / 'supervised_ranker_smoke_summary.md').write_text(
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
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
