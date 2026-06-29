#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence, TextIO


DEFAULT_KS = (20, 50, 100)
DEFAULT_PROFILES = ('m6e', 'm7f', 'm7i')
DEFAULT_BLEND_ALPHAS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
DEFAULT_FEATURE_POLICIES = (
    'lexical_query_coverage',
    'lexical_jaccard',
    'atom_tail_abs_share_max',
    'atom_top1_contrib_share_max',
    'm7i_sparse_dot',
    'atom_lowdf_sparse_dot_max',
    'atom_sparse_dot_max',
)
HARD_NEGATIVE_FEATURES = (
    'lexical_query_coverage',
    'lexical_jaccard',
    'atom_tail_abs_share_max',
    'atom_top1_contrib_share_max',
    'm7i_sparse_dot',
    'atom_sparse_dot_max',
)


@dataclass
class LinearRanker:
    name: str
    feature_key: str
    surface: str | None = None
    weights: dict[str, float] = field(default_factory=dict)
    grad_sq: dict[str, float] = field(default_factory=dict)
    updates: int = 0

    def score(self, record: dict[str, Any]) -> float:
        features = record[self.feature_key]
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'QA M7 Stage2 B10b constrained feature/listwise reranker smoke. '
            'Consumes B10a headroom candidate features, trains lightweight '
            'pairwise linear rankers on query-hash train, and evaluates '
            'RRF-relative headroom recovery. No checkpoint training is performed.'
        ),
    )
    parser.add_argument('--feature-table', type=Path, required=True)
    parser.add_argument('--b8-feature-table', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--l2', type=float, default=1e-5)
    parser.add_argument('--negatives-per-positive', type=int, default=64)
    parser.add_argument('--ks', default=','.join(str(k) for k in DEFAULT_KS))
    parser.add_argument('--blend-alphas', default=','.join(str(value) for value in DEFAULT_BLEND_ALPHAS))
    parser.add_argument('--loss-penalty', type=float, default=0.10)
    parser.add_argument('--example-limit', type=int, default=120)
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


def open_text(path: Path) -> TextIO:
    if path.suffix == '.gz':
        return gzip.open(path, 'rt', encoding='utf-8', newline='')
    return path.open(encoding='utf-8', newline='')


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def format_value(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, bool):
        return '1' if value else '0'
    if isinstance(value, float):
        return f'{value:.8g}'
    return str(value)


def write_tsv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(format_value(row.get(column)) for column in columns) + '\n')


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


def scale_feature(value: Any, scale: float = 1.0, lo: float = -5.0, hi: float = 5.0) -> float:
    return clipped(parse_float(value) * scale, lo, hi)


def feature_namespace(row: dict[str, str], *, include_rrf: bool) -> dict[str, float]:
    features: dict[str, float] = {'bias': 1.0}
    if include_rrf:
        features.update(
            {
                'candidate_order_rr': reciprocal_rank(row.get('candidate_order_rank')),
                'rrf_rank_rr': reciprocal_rank(row.get('rrf_rank')),
                'rrf_score_x20': scale_feature(row.get('rrf_score'), 20.0, 0.0, 5.0),
                'best_profile_score_raw_x0p1': scale_feature(row.get('best_profile_score_raw'), 0.1),
            },
        )
    features.update(
        {
            'lexical_overlap_count_x0p05': scale_feature(row.get('lexical_overlap_count'), 0.05, 0.0, 5.0),
            'lexical_jaccard': scale_feature(row.get('lexical_jaccard'), 1.0, 0.0, 1.0),
            'lexical_query_coverage': scale_feature(row.get('lexical_query_coverage'), 1.0, 0.0, 1.0),
            'lexical_doc_coverage': scale_feature(row.get('lexical_doc_coverage'), 1.0, 0.0, 1.0),
            'atom_sparse_dot_max_x5': scale_feature(row.get('atom_sparse_dot_max'), 5.0),
            'atom_sparse_dot_mean_x5': scale_feature(row.get('atom_sparse_dot_mean'), 5.0),
            'atom_lowdf_sparse_dot_max_x5': scale_feature(row.get('atom_lowdf_sparse_dot_max'), 5.0),
            'atom_shared_count_max_x0p02': scale_feature(row.get('atom_shared_count_max'), 0.02, 0.0, 5.0),
            'atom_shared_count_mean_x0p02': scale_feature(row.get('atom_shared_count_mean'), 0.02, 0.0, 5.0),
            'atom_shared_jaccard_max': scale_feature(row.get('atom_shared_jaccard_max'), 1.0, 0.0, 1.0),
            'atom_shared_jaccard_mean': scale_feature(row.get('atom_shared_jaccard_mean'), 1.0, 0.0, 1.0),
            'atom_tail_abs_share_max': scale_feature(row.get('atom_tail_abs_share_max'), 1.0, 0.0, 1.0),
            'atom_top1_contrib_share_max': scale_feature(row.get('atom_top1_contrib_share_max'), 1.0, 0.0, 1.0),
        },
    )
    for profile in DEFAULT_PROFILES:
        features[f'{profile}_shared_count_x0p02'] = scale_feature(
            row.get(f'{profile}_shared_count'),
            0.02,
            0.0,
            5.0,
        )
        features[f'{profile}_shared_jaccard'] = scale_feature(
            row.get(f'{profile}_shared_jaccard'),
            1.0,
            0.0,
            1.0,
        )
        features[f'{profile}_sparse_dot_x5'] = scale_feature(row.get(f'{profile}_sparse_dot'), 5.0)
        features[f'{profile}_lowdf_sparse_dot_x5'] = scale_feature(
            row.get(f'{profile}_lowdf_sparse_dot'),
            5.0,
        )
        features[f'{profile}_top1_contrib_share'] = scale_feature(
            row.get(f'{profile}_top1_contrib_share'),
            1.0,
            0.0,
            1.0,
        )
        features[f'{profile}_top3_contrib_share'] = scale_feature(
            row.get(f'{profile}_top3_contrib_share'),
            1.0,
            0.0,
            1.0,
        )
        features[f'{profile}_contrib_entropy_x0p2'] = scale_feature(
            row.get(f'{profile}_contrib_entropy'),
            0.2,
            0.0,
            5.0,
        )
        features[f'{profile}_query_shared_mass_share'] = scale_feature(
            row.get(f'{profile}_query_shared_mass_share'),
            1.0,
            0.0,
            1.0,
        )
        features[f'{profile}_doc_shared_mass_share'] = scale_feature(
            row.get(f'{profile}_doc_shared_mass_share'),
            1.0,
            0.0,
            1.0,
        )
        features[f'{profile}_tail_abs_share'] = scale_feature(
            row.get(f'{profile}_tail_abs_share'),
            1.0,
            0.0,
            1.0,
        )
    best_profile = row.get('atom_best_dot_profile') or 'missing'
    for profile in (*DEFAULT_PROFILES, 'missing'):
        features[f'atom_best_dot_profile={profile}'] = 1.0 if best_profile == profile else 0.0
    return features


def raw_feature_values(row: dict[str, str]) -> dict[str, float]:
    keys = set(DEFAULT_FEATURE_POLICIES) | set(HARD_NEGATIVE_FEATURES)
    for profile in DEFAULT_PROFILES:
        keys.update(
            {
                f'{profile}_sparse_dot',
                f'{profile}_lowdf_sparse_dot',
                f'{profile}_top1_contrib_share',
                f'{profile}_tail_abs_share',
            },
        )
    keys.update(
        {
            'lexical_overlap_count',
            'lexical_doc_coverage',
            'atom_sparse_dot_mean',
            'atom_shared_count_max',
            'atom_shared_jaccard_max',
        },
    )
    return {key: parse_float(row.get(key)) for key in keys}


def build_record(row: dict[str, str]) -> dict[str, Any]:
    return {
        'surface': row['surface'],
        'budget': row['budget'],
        'query_id': row['query_id'],
        'doc_id': row['doc_id'],
        'family': row['family'],
        'query_hash_split': row.get('query_hash_split') or 'unknown',
        'family_balanced_fold5': parse_optional_int(row.get('family_balanced_fold5')),
        'candidate_order': parse_optional_int(row.get('candidate_order_rank')) or 1_000_000,
        'rrf_rank': parse_optional_int(row.get('rrf_rank')),
        'rrf_score': parse_float(row.get('rrf_score')),
        'best_profile_score_raw': parse_float(row.get('best_profile_score_raw')),
        'label': parse_bool(row.get('label')),
        'query_m6e_rank': parse_optional_int(row.get('query_m6e_rank')),
        'query_rrf_rank': parse_optional_int(row.get('query_rrf_rank')),
        'query_pool_rank': parse_optional_int(row.get('query_pool_rank')),
        'features_full': feature_namespace(row, include_rrf=True),
        'features_evidence': feature_namespace(row, include_rrf=False),
        'raw': raw_feature_values(row),
    }


def load_query_groups(path: Path) -> list[list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames is None:
            raise ValueError(f'empty feature table: {path}')
        for row in reader:
            key = (row['surface'], row['budget'], row['query_id'])
            grouped.setdefault(key, []).append(build_record(row))
    return [grouped[key] for key in sorted(grouped)]


def model_specs(surfaces: Sequence[str]) -> dict[str, LinearRanker]:
    models = {
        'global_full_pairwise': LinearRanker('global_full_pairwise', 'features_full'),
        'global_evidence_pairwise': LinearRanker('global_evidence_pairwise', 'features_evidence'),
    }
    for surface in sorted(set(surfaces)):
        models[f'{surface}_full_pairwise'] = LinearRanker(
            f'{surface}_full_pairwise',
            'features_full',
            surface=surface,
        )
        models[f'{surface}_evidence_pairwise'] = LinearRanker(
            f'{surface}_evidence_pairwise',
            'features_evidence',
            surface=surface,
        )
    return models


def select_hard_negatives(
    records: Sequence[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    negatives = [record for record in records if not bool(record['label'])]
    if not negatives:
        return []
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_many(rows: Sequence[dict[str, Any]], take: int) -> None:
        for record in rows:
            if len(selected) >= limit:
                return
            doc_id = str(record['doc_id'])
            if doc_id in seen:
                continue
            seen.add(doc_id)
            selected.append(record)
            if take > 0 and len(selected) >= take:
                return

    add_many(
        sorted(negatives, key=lambda row: (-float(row['rrf_score']), int(row['candidate_order']))),
        max(1, limit // 2),
    )
    per_feature = max(2, limit // max(1, len(HARD_NEGATIVE_FEATURES)))
    for feature in HARD_NEGATIVE_FEATURES:
        add_many(
            sorted(
                negatives,
                key=lambda row: (
                    -float(row['raw'].get(feature, 0.0)),
                    -float(row['rrf_score']),
                    int(row['candidate_order']),
                ),
            ),
            len(selected) + per_feature,
        )
    if len(selected) < limit:
        add_many(
            sorted(
                negatives,
                key=lambda row: (
                    -float(row['best_profile_score_raw']),
                    -float(row['rrf_score']),
                    int(row['candidate_order']),
                ),
            ),
            limit,
        )
    return selected[:limit]


def train_query(
    model: LinearRanker,
    records: Sequence[dict[str, Any]],
    *,
    lr: float,
    l2: float,
    negatives_per_positive: int,
    query_weight: float,
) -> int:
    positives = [record for record in records if bool(record['label'])]
    negatives = select_hard_negatives(records, limit=negatives_per_positive)
    if not positives or not negatives:
        return 0
    updates = 0
    for positive in positives:
        positive_features = positive[model.feature_key]
        for negative in negatives:
            model.update_pair(
                positive_features,
                negative[model.feature_key],
                lr=lr,
                l2=l2,
                weight=query_weight,
            )
            updates += 1
    return updates


def train_models(
    *,
    query_groups: Sequence[Sequence[dict[str, Any]]],
    epochs: int,
    lr: float,
    l2: float,
    negatives_per_positive: int,
    progress_queries: int,
) -> dict[str, LinearRanker]:
    surfaces = sorted({records[0]['surface'] for records in query_groups if records})
    models = model_specs(surfaces)
    for epoch in range(1, epochs + 1):
        query_count = 0
        update_count = 0
        for records in query_groups:
            if not records:
                continue
            first = records[0]
            if first['query_hash_split'] != 'train':
                continue
            surface = first['surface']
            positives = sum(1 for record in records if bool(record['label']))
            if positives <= 0:
                continue
            query_weight = 1.0 / math.sqrt(float(positives))
            for model in models.values():
                if model.surface is not None and model.surface != surface:
                    continue
                update_count += train_query(
                    model,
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


def alpha_label(value: float) -> str:
    return f'{value:g}'.replace('.', 'p')


def policy_scores(
    *,
    records: Sequence[dict[str, Any]],
    models: dict[str, LinearRanker],
    alphas: Sequence[float],
) -> dict[str, list[float]]:
    surface = str(records[0]['surface'])
    output: dict[str, list[float]] = {
        'rrf': [float(record['rrf_score']) for record in records],
    }
    for feature in DEFAULT_FEATURE_POLICIES:
        output[f'feature_{feature}'] = [float(record['raw'].get(feature, 0.0)) for record in records]
    for model_name, model in sorted(models.items()):
        if model.surface is not None and model.surface != surface:
            continue
        raw_scores = [model.score(record) for record in records]
        output[model_name] = raw_scores
        z_values = model_score_z(raw_scores)
        for alpha in alphas:
            output[f'{model_name}_rrf_blend_{alpha_label(alpha)}'] = [
                float(record['rrf_score']) + float(alpha) * z_value
                for record, z_value in zip(records, z_values)
            ]
    return output


def first_positive_rank_by_scores(
    records: Sequence[dict[str, Any]],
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


def best_positive_payload(
    records: Sequence[dict[str, Any]],
    scores: Sequence[float],
) -> dict[str, Any] | None:
    best: tuple[tuple[float, float, int], dict[str, Any], float] | None = None
    for record, score in zip(records, scores):
        if not bool(record['label']):
            continue
        key = (float(score), float(record['rrf_score']), -int(record['candidate_order']))
        if best is None or key > best[0]:
            best = (key, record, float(score))
    if best is None:
        return None
    key, record, score = best
    return {
        'doc_id': record['doc_id'],
        'rrf_rank': record['rrf_rank'],
        'rrf_score': record['rrf_score'],
        'candidate_order': record['candidate_order'],
        'policy_score': score,
    }


def new_stats(ks: Sequence[int]) -> dict[str, Any]:
    stats: dict[str, Any] = {
        'candidate_rank_count': 0,
        'candidate_rank_sum': 0.0,
        'queries': 0,
        'rrf_rank_count': 0,
        'rrf_rank_sum': 0.0,
    }
    for k in ks:
        stats[f'rrf_hit_count@{k}'] = 0
        stats[f'candidate_hit_count@{k}'] = 0
        stats[f'gain_vs_rrf@{k}'] = 0
        stats[f'loss_vs_rrf@{k}'] = 0
    return stats


def add_rank_stats(
    stats: dict[str, Any],
    *,
    rrf_rank: int | None,
    candidate_rank: int | None,
    ks: Sequence[int],
) -> None:
    stats['queries'] += 1
    if rrf_rank is not None:
        stats['rrf_rank_count'] += 1
        stats['rrf_rank_sum'] += float(rrf_rank)
    if candidate_rank is not None:
        stats['candidate_rank_count'] += 1
        stats['candidate_rank_sum'] += float(candidate_rank)
    for k in ks:
        rrf_hit = rank_hit(rrf_rank, k)
        candidate_hit = rank_hit(candidate_rank, k)
        stats[f'rrf_hit_count@{k}'] += int(rrf_hit)
        stats[f'candidate_hit_count@{k}'] += int(candidate_hit)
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
        rrf_count = int(stats[f'rrf_hit_count@{k}'])
        candidate_count = int(stats[f'candidate_hit_count@{k}'])
        gain_rrf = int(stats[f'gain_vs_rrf@{k}'])
        loss_rrf = int(stats[f'loss_vs_rrf@{k}'])
        row[f'rrf_hit@{k}'] = rrf_count / queries
        row[f'candidate_hit@{k}'] = candidate_count / queries
        row[f'delta_vs_rrf@{k}'] = (candidate_count - rrf_count) / queries
        row[f'gain_vs_rrf@{k}'] = gain_rrf
        row[f'loss_vs_rrf@{k}'] = loss_rrf
        row[f'net_vs_rrf@{k}'] = gain_rrf - loss_rrf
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
        add_rank_stats(stats, rrf_rank=rrf_rank, candidate_rank=candidate_rank, ks=ks)


def evaluate_policies(
    *,
    query_groups: Sequence[Sequence[dict[str, Any]]],
    models: dict[str, LinearRanker],
    alphas: Sequence[float],
    ks: Sequence[int],
    progress_queries: int,
) -> tuple[
    dict[tuple[str, str, str], dict[str, Any]],
    dict[tuple[str, str, str, str], dict[str, Any]],
    dict[tuple[str, str, int, str], dict[str, Any]],
    dict[tuple[str, str, str, str], dict[str, Any]],
    dict[tuple[str, str, str], dict[str, int | None]],
    dict[tuple[str, str, str], dict[str, Any]],
    int,
    int,
]:
    stats_all: dict[tuple[str, str, str], dict[str, Any]] = {}
    stats_split: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    stats_fold: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    stats_family: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    rank_by_query_policy: dict[tuple[str, str, str], dict[str, int | None]] = {}
    examples_by_query_policy: dict[tuple[str, str, str], dict[str, Any]] = {}
    query_count = 0
    row_count = 0
    for records in query_groups:
        if not records:
            continue
        first = records[0]
        surface = str(first['surface'])
        budget = str(first['budget'])
        query_id = str(first['query_id'])
        split = str(first['query_hash_split'])
        family = str(first['family'])
        fold = int(first['family_balanced_fold5'] if first['family_balanced_fold5'] is not None else -1)
        key = (surface, budget, query_id)
        scores_by_policy = policy_scores(records=records, models=models, alphas=alphas)
        rrf_rank = first_positive_rank_by_scores(records, scores_by_policy['rrf'])
        rank_by_query_policy[key] = {}
        examples_by_query_policy[key] = {
            'surface': surface,
            'budget': budget,
            'query_id': query_id,
            'family': family,
            'split': split,
            'fold': fold,
            'rrf_rank': rrf_rank,
            'query_m6e_rank': first.get('query_m6e_rank'),
            'query_pool_rank': first.get('query_pool_rank'),
            'policies': {},
        }
        for policy, scores in scores_by_policy.items():
            candidate_rank = first_positive_rank_by_scores(records, scores)
            rank_by_query_policy[key][policy] = candidate_rank
            payload = best_positive_payload(records, scores)
            if payload is not None:
                payload['candidate_rank'] = candidate_rank
                examples_by_query_policy[key]['policies'][policy] = payload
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
                rrf_rank=rrf_rank,
                candidate_rank=candidate_rank,
                ks=ks,
            )
        query_count += 1
        row_count += len(records)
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
    return (
        stats_all,
        stats_split,
        stats_fold,
        stats_family,
        rank_by_query_policy,
        examples_by_query_policy,
        query_count,
        row_count,
    )


def metric_columns(ks: Sequence[int]) -> list[str]:
    columns = [
        'queries',
        'rrf_first_positive_rank_mean',
        'candidate_first_positive_rank_mean',
    ]
    for k in ks:
        columns.extend(
            [
                f'rrf_hit@{k}',
                f'candidate_hit@{k}',
                f'delta_vs_rrf@{k}',
                f'gain_vs_rrf@{k}',
                f'loss_vs_rrf@{k}',
                f'net_vs_rrf@{k}',
                f'loss_rate_vs_rrf@{k}',
            ],
        )
    columns.append('selection_objective')
    return columns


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
            -float(item[1].get('candidate_hit@50', 0.0)),
            int(item[1].get('loss_vs_rrf@100', 0)),
            item[0],
        ),
    )[0]


def build_selection_rows(
    *,
    stats_all: dict[tuple[str, str, str], dict[str, Any]],
    stats_split: dict[tuple[str, str, str, str], dict[str, Any]],
    stats_fold: dict[tuple[str, str, int, str], dict[str, Any]],
    ks: Sequence[int],
    loss_penalty: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    surfaces_budgets = sorted({(surface, budget) for surface, budget, _policy in stats_all})
    for surface, budget in surfaces_budgets:
        policy_names = sorted(
            {
                policy
                for stat_surface, stat_budget, policy in stats_all
                if stat_surface == surface and stat_budget == budget
            },
        )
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
    min_queries: int = 8,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    wanted = {
        'rrf',
        'feature_lexical_query_coverage',
        'feature_atom_tail_abs_share_max',
        'feature_atom_top1_contrib_share_max',
    } | set(selected_policies)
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
                    'feature_set': model.feature_key,
                    'surface': model.surface or 'ALL',
                    'feature': feature,
                    'weight': weight,
                    'abs_weight': abs(weight),
                    'updates': model.updates,
                },
            )
    return rows


def selected_policy_by_surface(selection_rows: Sequence[dict[str, Any]]) -> dict[tuple[str, str], str]:
    output: dict[tuple[str, str], str] = {}
    for row in selection_rows:
        if row['scheme'] == 'query_hash_train_select' and row['eval_group'] == 'all':
            output[(str(row['surface']), str(row['budget']))] = str(row['selected_policy'])
    return output


def iter_b8_query_groups(path: Path) -> Iterable[list[dict[str, str]]]:
    with open_text(path) as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames is None:
            raise ValueError(f'empty B8 feature table: {path}')
        current_key: tuple[str, str, str] | None = None
        current_rows: list[dict[str, str]] = []
        for row in reader:
            key = (row['surface'], row['budget'], row['query_id'])
            if current_key is not None and key != current_key:
                yield current_rows
                current_rows = []
            current_key = key
            current_rows.append(row)
        if current_rows:
            yield current_rows


def first_positive_rank_b8_rrf(rows: Sequence[dict[str, str]]) -> int | None:
    records = [
        {
            'label': parse_bool(row.get('label')),
            'rrf_score': parse_float(row.get('rrf_score')),
            'candidate_order': parse_optional_int(row.get('candidate_order_rank')) or 1_000_000,
        }
        for row in rows
    ]
    scores = [float(record['rrf_score']) for record in records]
    return first_positive_rank_by_scores(records, scores)


def build_oracle_allquery_rows(
    *,
    b8_feature_table: Path,
    selected_by_surface: dict[tuple[str, str], str],
    rank_by_query_policy: dict[tuple[str, str, str], dict[str, int | None]],
    ks: Sequence[int],
    loss_penalty: float,
    progress_queries: int,
) -> list[dict[str, Any]]:
    stats_all: dict[tuple[str, str], dict[str, Any]] = {}
    gated_counts: Counter[tuple[str, str]] = Counter()
    gated_hit_counts: Counter[tuple[str, str, int]] = Counter()
    query_count = 0
    row_count = 0
    for rows in iter_b8_query_groups(b8_feature_table):
        first = rows[0]
        surface = first['surface']
        budget = first['budget']
        query_id = first['query_id']
        key = (surface, budget, query_id)
        rrf_rank = first_positive_rank_b8_rrf(rows)
        selected_policy = selected_by_surface.get((surface, budget))
        candidate_rank = rrf_rank
        if selected_policy is not None:
            policy_ranks = rank_by_query_policy.get(key)
            if policy_ranks is not None and selected_policy in policy_ranks:
                candidate_rank = policy_ranks[selected_policy]
                gated_counts[(surface, budget)] += 1
                for k in ks:
                    if rank_hit(candidate_rank, k) and not rank_hit(rrf_rank, k):
                        gated_hit_counts[(surface, budget, k)] += 1
        add_rank_stats(
            stats_all.setdefault((surface, budget), new_stats(ks)),
            rrf_rank=rrf_rank,
            candidate_rank=candidate_rank,
            ks=ks,
        )
        query_count += 1
        row_count += len(rows)
        if progress_queries > 0 and query_count % progress_queries == 0:
            print(
                json.dumps(
                    {
                        'phase': 'oracle_allquery_eval',
                        'queries': query_count,
                        'rows': row_count,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    output: list[dict[str, Any]] = []
    for surface, budget in sorted(stats_all):
        metrics = stats_to_metrics(stats_all[(surface, budget)], ks, loss_penalty)
        row: dict[str, Any] = {
            'surface': surface,
            'budget': budget,
            'policy': 'oracle_headroom_gate_train_selected',
            'selected_policy': selected_by_surface.get((surface, budget), ''),
            'gated_headroom_queries': gated_counts[(surface, budget)],
            **metrics,
        }
        for k in ks:
            row[f'gated_gain_queries@{k}'] = gated_hit_counts[(surface, budget, k)]
        output.append(row)
    return output


def build_examples(
    *,
    examples_by_query_policy: dict[tuple[str, str, str], dict[str, Any]],
    selected_by_surface: dict[tuple[str, str], str],
    limit: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, payload in sorted(examples_by_query_policy.items()):
        surface, budget, _query_id = key
        selected_policy = selected_by_surface.get((surface, budget))
        if not selected_policy:
            continue
        policy_payload = payload.get('policies', {}).get(selected_policy)
        if not policy_payload:
            continue
        rrf_rank = payload.get('rrf_rank')
        candidate_rank = policy_payload.get('candidate_rank')
        if not (rank_hit(candidate_rank, 100) and not rank_hit(rrf_rank, 100)):
            continue
        rows.append(
            {
                'surface': surface,
                'budget': budget,
                'query_id': payload['query_id'],
                'family': payload['family'],
                'split': payload['split'],
                'fold': payload['fold'],
                'selected_policy': selected_policy,
                'rrf_rank': rrf_rank,
                'candidate_rank': candidate_rank,
                'query_m6e_rank': payload.get('query_m6e_rank'),
                'query_pool_rank': payload.get('query_pool_rank'),
                'positive': policy_payload,
            },
        )
        if len(rows) >= limit:
            break
    return rows


def markdown_summary(
    *,
    feature_table: Path,
    b8_feature_table: Path | None,
    query_count: int,
    row_count: int,
    selection_rows: Sequence[dict[str, Any]],
    display_rows: Sequence[dict[str, Any]],
    oracle_rows: Sequence[dict[str, Any]],
) -> str:
    lines = [
        '# QA M7 Stage2 B10b Constrained Feature Reranker Smoke',
        '',
        'Pairwise linear feature/listwise smoke over B10a headroom candidates. '
        'No checkpoint was trained or modified.',
        '',
        f'b10a_feature_table = `{feature_table}`',
        f'b8_feature_table = `{b8_feature_table}`' if b8_feature_table else 'b8_feature_table = ``',
        f'headroom_queries = {query_count}',
        f'candidate_rows = {row_count}',
        '',
        'Important caveat: B10a headroom is label-derived. Headroom-only gains and '
        'oracle-gated all-query impact are diagnostic upper bounds, not deployable '
        'RRF no-harm proof.',
        '',
        '## Train-Selected Policies',
        '',
        '| scheme | surface | budget | selector | eval | policy | hit@20 | hit@50 | hit@100 | delta vs RRF@100 | loss vs RRF@100 |',
        '| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in selection_rows:
        lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['scheme']),
                    str(row['surface']),
                    str(row['budget']),
                    str(row['selector_group']),
                    str(row['eval_group']),
                    str(row['selected_policy']),
                    f'{float(row.get("candidate_hit@20", 0.0)):.6f}',
                    f'{float(row.get("candidate_hit@50", 0.0)):.6f}',
                    f'{float(row.get("candidate_hit@100", 0.0)):.6f}',
                    f'{float(row.get("delta_vs_rrf@100", 0.0)):+.6f}',
                    str(row.get('loss_vs_rrf@100', '')),
                ],
            )
            + ' |',
        )
    lines.extend(
        [
            '',
            '## Headroom Policy Comparison',
            '',
            '| surface | budget | policy | hit@20 | hit@50 | hit@100 | mean rank |',
            '| --- | --- | --- | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in display_rows:
        lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    str(row['budget']),
                    str(row['policy']),
                    f'{float(row.get("candidate_hit@20", 0.0)):.6f}',
                    f'{float(row.get("candidate_hit@50", 0.0)):.6f}',
                    f'{float(row.get("candidate_hit@100", 0.0)):.6f}',
                    f'{float(row.get("candidate_first_positive_rank_mean", 0.0)):.2f}',
                ],
            )
            + ' |',
        )
    if oracle_rows:
        lines.extend(
            [
                '',
                '## Oracle-Gated All-Query Impact',
                '',
                '| surface | budget | selected policy | gated queries | hit@20 | hit@50 | hit@100 | delta vs RRF@100 | loss vs RRF@100 |',
                '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
            ],
        )
        for row in oracle_rows:
            lines.append(
                '| '
                + ' | '.join(
                    [
                        str(row['surface']),
                        str(row['budget']),
                        str(row['selected_policy']),
                        str(row['gated_headroom_queries']),
                        f'{float(row.get("candidate_hit@20", 0.0)):.6f}',
                        f'{float(row.get("candidate_hit@50", 0.0)):.6f}',
                        f'{float(row.get("candidate_hit@100", 0.0)):.6f}',
                        f'{float(row.get("delta_vs_rrf@100", 0.0)):+.6f}',
                        str(row.get('loss_vs_rrf@100', '')),
                    ],
                )
                + ' |',
            )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    if int(args.epochs) <= 0:
        raise ValueError('--epochs must be positive')
    if int(args.negatives_per_positive) <= 0:
        raise ValueError('--negatives-per-positive must be positive')
    ks = parse_ks(str(args.ks))
    alphas = parse_floats(str(args.blend_alphas))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    query_groups = load_query_groups(args.feature_table)
    if not query_groups:
        raise ValueError(f'no query groups loaded from {args.feature_table}')

    split_counts = Counter(records[0]['query_hash_split'] for records in query_groups if records)
    surface_counts = Counter(records[0]['surface'] for records in query_groups if records)
    models = train_models(
        query_groups=query_groups,
        epochs=int(args.epochs),
        lr=float(args.lr),
        l2=float(args.l2),
        negatives_per_positive=int(args.negatives_per_positive),
        progress_queries=int(args.progress_queries),
    )
    (
        stats_all,
        stats_split,
        stats_fold,
        stats_family,
        rank_by_query_policy,
        examples_by_query_policy,
        query_count,
        row_count,
    ) = evaluate_policies(
        query_groups=query_groups,
        models=models,
        alphas=alphas,
        ks=ks,
        progress_queries=int(args.progress_queries),
    )

    policy_rows = policy_summary_rows(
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
        ks=ks,
        loss_penalty=float(args.loss_penalty),
    )
    selected_policies = {str(row['selected_policy']) for row in selection_rows}
    selected_by_surface = selected_policy_by_surface(selection_rows)
    family_rows = build_family_rows(
        stats_family=stats_family,
        selected_policies=selected_policies,
        ks=ks,
        loss_penalty=float(args.loss_penalty),
    )
    weights = model_weight_rows(models)
    oracle_rows: list[dict[str, Any]] = []
    if args.b8_feature_table is not None:
        oracle_rows = build_oracle_allquery_rows(
            b8_feature_table=args.b8_feature_table,
            selected_by_surface=selected_by_surface,
            rank_by_query_policy=rank_by_query_policy,
            ks=ks,
            loss_penalty=float(args.loss_penalty),
            progress_queries=int(args.progress_queries),
        )
    examples = build_examples(
        examples_by_query_policy=examples_by_query_policy,
        selected_by_surface=selected_by_surface,
        limit=int(args.example_limit),
    )

    metric_cols = metric_columns(ks)
    write_tsv(
        args.output_dir / 'b10b_constrained_reranker_policy_summary.tsv',
        policy_rows,
        ['surface', 'budget', 'group_scheme', 'group', 'policy', *metric_cols],
    )
    write_tsv(
        args.output_dir / 'b10b_constrained_reranker_selection.tsv',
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
        args.output_dir / 'b10b_constrained_reranker_family_summary.tsv',
        family_rows,
        ['surface', 'budget', 'family', 'policy', *metric_cols],
    )
    write_tsv(
        args.output_dir / 'b10b_constrained_reranker_model_weights.tsv',
        weights,
        ['model', 'feature_set', 'surface', 'feature', 'weight', 'abs_weight', 'updates'],
    )
    if oracle_rows:
        oracle_columns = [
            'surface',
            'budget',
            'policy',
            'selected_policy',
            'gated_headroom_queries',
            *metric_cols,
            *[f'gated_gain_queries@{k}' for k in ks],
        ]
        write_tsv(
            args.output_dir / 'b10b_oracle_allquery_impact.tsv',
            oracle_rows,
            oracle_columns,
        )
    with (args.output_dir / 'b10b_constrained_reranker_examples.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for row in examples:
            handle.write(json.dumps(row, sort_keys=True) + '\n')

    display_rows = [
        row
        for row in policy_rows
        if row['group_scheme'] == 'all'
        and (
            row['policy'] == 'rrf'
            or row['policy'] in selected_policies
            or row['policy'] in {
                'feature_lexical_query_coverage',
                'feature_lexical_jaccard',
                'feature_atom_tail_abs_share_max',
                'feature_atom_top1_contrib_share_max',
            }
        )
    ]
    display_rows = sorted(
        display_rows,
        key=lambda row: (
            str(row['surface']),
            str(row['budget']),
            -float(row.get('candidate_hit@100', 0.0)),
            -float(row.get('candidate_hit@50', 0.0)),
            str(row['policy']),
        ),
    )

    summary = {
        'b8_feature_table': str(args.b8_feature_table) if args.b8_feature_table else '',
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
                'feature_set': model.feature_key,
                'features': len(model.weights),
                'surface': model.surface,
                'updates': model.updates,
            }
            for name, model in sorted(models.items())
        },
        'negatives_per_positive': int(args.negatives_per_positive),
        'oracle_allquery_rows': len(oracle_rows),
        'queries': query_count,
        'schema_version': 1,
        'selected_by_surface': {f'{k[0]}/{k[1]}': v for k, v in sorted(selected_by_surface.items())},
        'selected_policies': sorted(selected_policies),
        'split_counts': dict(sorted(split_counts.items())),
        'surface_counts': dict(sorted(surface_counts.items())),
        'policy_summary_tsv': str(args.output_dir / 'b10b_constrained_reranker_policy_summary.tsv'),
        'selection_tsv': str(args.output_dir / 'b10b_constrained_reranker_selection.tsv'),
        'family_summary_tsv': str(args.output_dir / 'b10b_constrained_reranker_family_summary.tsv'),
        'model_weights_tsv': str(args.output_dir / 'b10b_constrained_reranker_model_weights.tsv'),
        'oracle_allquery_impact_tsv': str(args.output_dir / 'b10b_oracle_allquery_impact.tsv')
        if oracle_rows
        else '',
        'examples_jsonl': str(args.output_dir / 'b10b_constrained_reranker_examples.jsonl'),
        'caveat': (
            'B10a headroom is label-derived; headroom-only and oracle-gated all-query '
            'results are diagnostic upper bounds, not deployable no-harm proof.'
        ),
    }
    summary_path = args.output_dir / 'b10b_constrained_reranker_summary.json'
    write_json(summary_path, summary)
    (args.output_dir / 'b10b_constrained_reranker_summary.md').write_text(
        markdown_summary(
            feature_table=args.feature_table,
            b8_feature_table=args.b8_feature_table,
            query_count=query_count,
            row_count=row_count,
            selection_rows=selection_rows,
            display_rows=display_rows,
            oracle_rows=oracle_rows,
        ),
        encoding='utf-8',
    )

    print(
        json.dumps(
            {
                'candidate_rows': row_count,
                'queries': query_count,
                'selected_by_surface': {f'{k[0]}/{k[1]}': v for k, v in sorted(selected_by_surface.items())},
                'summary': str(summary_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
