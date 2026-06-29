#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence, TextIO


DEFAULT_KS = (20, 50, 100)
DEFAULT_PROFILES = ('m6e', 'm7f', 'm7i')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'QA M7 Stage2 B9 mechanism/error transition audit. Recomputes '
            'M6E/RRF/B8c/B8d query transitions from the B8 feature table and '
            'B8d model weights. No training is performed.'
        ),
    )
    parser.add_argument('--feature-table', type=Path, required=True)
    parser.add_argument('--balanced-query-manifest', type=Path, required=True)
    parser.add_argument('--b8d-model-weights', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ks', default=','.join(str(k) for k in DEFAULT_KS))
    parser.add_argument('--example-limit', type=int, default=80)
    parser.add_argument('--progress-queries', type=int, default=2000)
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


def format_value(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.8g}'
    if isinstance(value, bool):
        return '1' if value else '0'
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


def k60(value: Any) -> float:
    rank = parse_optional_int(value)
    if rank is None or rank <= 0:
        return 0.0
    return 1.0 / (60.0 + float(rank))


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


def load_model_weights(path: Path) -> dict[str, dict[str, float]]:
    weights: dict[str, dict[str, float]] = defaultdict(dict)
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames is None:
            raise ValueError(f'empty model weights: {path}')
        for row in reader:
            weights[row['model']][row['feature']] = float(row['weight'])
    return dict(weights)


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


def b8c_components(row: dict[str, str]) -> dict[str, float]:
    score_z_sum = 0.0
    for profile in DEFAULT_PROFILES:
        score_z_sum += clipped(parse_float(row.get(f'{profile}_score_z')), -10.0, 10.0)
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


def b8c_policy(surface: str) -> tuple[str, dict[str, float]]:
    if surface == 'qa_heldout':
        return 'rrf_anchor100_2', {'rrf': 1.0, 'anchor100001': 2.0}
    if surface == 'mix_dev_fullold':
        return 'rrf_expansion_025', {'rrf': 1.0, 'm7f': 0.25, 'm7i': 0.25}
    return 'rrf', {'rrf': 1.0}


def score_weighted(features: dict[str, float], weights: dict[str, float]) -> float:
    return sum(weights.get(key, 0.0) * value for key, value in features.items())


def score_model(features: dict[str, float], weights: dict[str, float]) -> float:
    return sum(weights.get(key, 0.0) * value for key, value in features.items())


def b8d_policy(surface: str) -> tuple[str, str, float]:
    if surface == 'qa_heldout':
        return 'mix_dev_fullold_pairwise_rrf_blend_1p0', 'mix_dev_fullold_pairwise', 1.0
    if surface == 'mix_dev_fullold':
        return 'qa_heldout_pairwise_rrf_blend_0p25', 'qa_heldout_pairwise', 0.25
    return 'global_pairwise_rrf_blend_0p5', 'global_pairwise', 0.5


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


def score_z(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / max(1, len(values))
    std = math.sqrt(var)
    if std <= 1e-12:
        std = 1.0
    return [(value - mean) / std for value in values]


def first_positive_rank(records: Sequence[dict[str, Any]], scores: Sequence[float]) -> int | None:
    best_positive: tuple[float, float, int] | None = None
    keys: list[tuple[float, float, int]] = []
    for record, score in zip(records, scores):
        key = (float(score), float(record['rrf_score']), -int(record['candidate_order']))
        keys.append(key)
        if bool(record['label']):
            if best_positive is None or key > best_positive:
                best_positive = key
    if best_positive is None:
        return None
    return sum(1 for key in keys if key > best_positive) + 1


def build_records(
    query_rows: Sequence[dict[str, str]],
    *,
    surface: str,
    weights: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], str, str]:
    b8c_name, b8c_weights = b8c_policy(surface)
    b8d_name, b8d_model, b8d_alpha = b8d_policy(surface)
    if b8d_model not in weights:
        raise KeyError(f'missing B8d model weights: {b8d_model}')
    records: list[dict[str, Any]] = []
    raw_b8d_scores: list[float] = []
    for row in query_rows:
        numeric = numeric_features(row)
        raw_b8d = score_model(numeric, weights[b8d_model])
        raw_b8d_scores.append(raw_b8d)
        b8c_score = score_weighted(b8c_components(row), b8c_weights)
        records.append(
            {
                'candidate_order': parse_optional_int(row.get('candidate_order_rank')) or 1_000_000,
                'doc_id': row['doc_id'],
                'label': parse_bool(row.get('label')),
                'rrf_rank_field': parse_optional_int(row.get('rrf_rank')),
                'rrf_score': parse_float(row.get('rrf_score')),
                'b8c_score': b8c_score,
                'raw_b8d_score': raw_b8d,
                'm6e_rank': parse_optional_int(row.get('m6e_rank')),
                'm7f_rank': parse_optional_int(row.get('m7f_rank')),
                'm7i_rank': parse_optional_int(row.get('m7i_rank')),
                'profile_support_count': parse_optional_int(row.get('profile_support_count')) or 0,
                'best_rank_profile': row.get('best_rank_profile') or '',
                'best_rank': parse_optional_int(row.get('best_rank')),
            },
        )
    for record, z_value in zip(records, score_z(raw_b8d_scores)):
        record['b8d_score'] = float(record['rrf_score']) + float(b8d_alpha) * 0.001 * z_value
    return records, b8c_name, b8d_name


def top_candidates(
    records: Sequence[dict[str, Any]],
    score_name: str,
    *,
    limit: int,
) -> list[dict[str, Any]]:
    ranked = sorted(
        records,
        key=lambda record: (
            -float(record[score_name]),
            -float(record['rrf_score']),
            int(record['candidate_order']),
        ),
    )
    output = []
    for rank, record in enumerate(ranked[:limit], start=1):
        output.append(candidate_payload(record, rank=rank, score_name=score_name))
    return output


def positive_candidates(records: Sequence[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    positives = [record for record in records if bool(record['label'])]
    positives = sorted(
        positives,
        key=lambda record: (
            int(record['rrf_rank_field'] or 1_000_000),
            int(record['candidate_order']),
        ),
    )
    return [
        candidate_payload(record, rank=index, score_name='rrf_score')
        for index, record in enumerate(positives[:limit], start=1)
    ]


def candidate_payload(
    record: dict[str, Any],
    *,
    rank: int,
    score_name: str,
) -> dict[str, Any]:
    return {
        'rank': rank,
        'doc_id': record['doc_id'],
        'label': int(bool(record['label'])),
        'score': float(record[score_name]),
        'rrf_rank': record.get('rrf_rank_field'),
        'rrf_score': float(record['rrf_score']),
        'candidate_order': record['candidate_order'],
        'm6e_rank': record.get('m6e_rank'),
        'm7f_rank': record.get('m7f_rank'),
        'm7i_rank': record.get('m7i_rank'),
        'profile_support_count': record.get('profile_support_count'),
        'best_rank_profile': record.get('best_rank_profile'),
        'best_rank': record.get('best_rank'),
    }


def bool_int(value: bool) -> int:
    return 1 if value else 0


def query_categories(row: dict[str, Any]) -> list[str]:
    cats: list[str] = []
    m6e = bool(row['m6e_hit@100'])
    rrf = bool(row['rrf_hit@100'])
    b8c = bool(row['b8c_hit@100'])
    b8d = bool(row['b8d_hit@100'])
    pool = row.get('pool_rank')
    if rrf and not m6e:
        cats.append('rrf_gain_vs_m6e_100')
    if m6e and not rrf:
        cats.append('rrf_loss_vs_m6e_100')
    if b8c and not rrf:
        cats.append('b8c_gain_vs_rrf_100')
    if rrf and not b8c:
        cats.append('b8c_loss_vs_rrf_100')
    if b8d and not rrf:
        cats.append('b8d_gain_vs_rrf_100')
    if rrf and not b8d:
        cats.append('b8d_loss_vs_rrf_100')
    if pool is not None and not rrf:
        cats.append('pool_headroom_rrf_miss_100')
    if pool is not None and not m6e:
        cats.append('pool_headroom_m6e_miss_100')
    if not cats:
        cats.append('stable_no_transition_100')
    return cats


def build_query_transition(
    *,
    query_rows: Sequence[dict[str, str]],
    manifest: dict[tuple[str, str, str], dict[str, Any]],
    weights: dict[str, dict[str, float]],
    ks: Sequence[int],
) -> tuple[dict[str, Any], list[dict[str, Any]], str, str]:
    first = query_rows[0]
    surface, budget, query_id = query_identity(first)
    manifest_row = manifest.get((surface, budget, query_id))
    if manifest_row is None:
        raise KeyError(f'missing balanced manifest row: {(surface, budget, query_id)}')
    records, b8c_name, b8d_name = build_records(query_rows, surface=surface, weights=weights)
    ranks = {
        'm6e': parse_optional_int(first.get('query_m6e_first_positive_rank_target')),
        'rrf': first_positive_rank(records, [float(record['rrf_score']) for record in records]),
        'b8c': first_positive_rank(records, [float(record['b8c_score']) for record in records]),
        'b8d': first_positive_rank(records, [float(record['b8d_score']) for record in records]),
        'pool': min(
            [int(record['candidate_order']) for record in records if bool(record['label'])],
            default=None,
        ),
    }
    row: dict[str, Any] = {
        'surface': surface,
        'budget': budget,
        'query_id': query_id,
        'family': first['family_audit_only'],
        'query_hash_split': first['query_hash_split'],
        'family_balanced_fold5': int(manifest_row['family_balanced_fold5']),
        'b8c_policy': b8c_name,
        'b8d_policy': b8d_name,
        'm6e_rank': ranks['m6e'],
        'rrf_rank': ranks['rrf'],
        'b8c_rank': ranks['b8c'],
        'b8d_rank': ranks['b8d'],
        'pool_rank': ranks['pool'],
    }
    for policy, rank in ranks.items():
        if policy == 'pool':
            continue
        for k in ks:
            row[f'{policy}_hit@{k}'] = bool_int(rank_hit(rank, k))
    for k in ks:
        row[f'rrf_delta_vs_m6e@{k}'] = row[f'rrf_hit@{k}'] - row[f'm6e_hit@{k}']
        row[f'b8c_delta_vs_rrf@{k}'] = row[f'b8c_hit@{k}'] - row[f'rrf_hit@{k}']
        row[f'b8d_delta_vs_rrf@{k}'] = row[f'b8d_hit@{k}'] - row[f'rrf_hit@{k}']
    cats = query_categories(row)
    row['categories'] = ','.join(cats)
    return row, records, b8c_name, b8d_name


def make_example(
    category: str,
    row: dict[str, Any],
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return {
        'category': category,
        'surface': row['surface'],
        'budget': row['budget'],
        'query_id': row['query_id'],
        'family': row['family'],
        'query_hash_split': row['query_hash_split'],
        'family_balanced_fold5': row['family_balanced_fold5'],
        'b8c_policy': row['b8c_policy'],
        'b8d_policy': row['b8d_policy'],
        'ranks': {
            'm6e': row['m6e_rank'],
            'rrf': row['rrf_rank'],
            'b8c': row['b8c_rank'],
            'b8d': row['b8d_rank'],
            'pool': row['pool_rank'],
        },
        'top_rrf_candidates': top_candidates(records, 'rrf_score', limit=10),
        'top_b8c_candidates': top_candidates(records, 'b8c_score', limit=10),
        'top_b8d_candidates': top_candidates(records, 'b8d_score', limit=10),
        'positive_candidates_by_rrf': positive_candidates(records, limit=10),
    }


def group_metrics(
    rows: Sequence[dict[str, Any]],
    *,
    group_keys: Sequence[str],
    ks: Sequence[int],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)
    output: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items()):
        queries = max(1, len(group))
        payload = {column: value for column, value in zip(group_keys, key)}
        payload['queries'] = len(group)
        for policy in ('m6e', 'rrf', 'b8c', 'b8d'):
            finite_ranks = [row[f'{policy}_rank'] for row in group if row.get(f'{policy}_rank') is not None]
            payload[f'{policy}_rank_mean'] = (
                sum(float(rank) for rank in finite_ranks) / len(finite_ranks)
                if finite_ranks
                else 0.0
            )
            for k in ks:
                payload[f'{policy}_hit@{k}'] = (
                    sum(int(row[f'{policy}_hit@{k}']) for row in group) / queries
                )
        for k in ks:
            payload[f'rrf_delta_vs_m6e@{k}'] = payload[f'rrf_hit@{k}'] - payload[f'm6e_hit@{k}']
            payload[f'b8c_delta_vs_rrf@{k}'] = payload[f'b8c_hit@{k}'] - payload[f'rrf_hit@{k}']
            payload[f'b8d_delta_vs_rrf@{k}'] = payload[f'b8d_hit@{k}'] - payload[f'rrf_hit@{k}']
            payload[f'rrf_gain_vs_m6e@{k}'] = sum(
                1 for row in group if row[f'rrf_hit@{k}'] and not row[f'm6e_hit@{k}']
            )
            payload[f'rrf_loss_vs_m6e@{k}'] = sum(
                1 for row in group if row[f'm6e_hit@{k}'] and not row[f'rrf_hit@{k}']
            )
            payload[f'b8c_gain_vs_rrf@{k}'] = sum(
                1 for row in group if row[f'b8c_hit@{k}'] and not row[f'rrf_hit@{k}']
            )
            payload[f'b8c_loss_vs_rrf@{k}'] = sum(
                1 for row in group if row[f'rrf_hit@{k}'] and not row[f'b8c_hit@{k}']
            )
            payload[f'b8d_gain_vs_rrf@{k}'] = sum(
                1 for row in group if row[f'b8d_hit@{k}'] and not row[f'rrf_hit@{k}']
            )
            payload[f'b8d_loss_vs_rrf@{k}'] = sum(
                1 for row in group if row[f'rrf_hit@{k}'] and not row[f'b8d_hit@{k}']
            )
        payload['pool_has_positive'] = sum(1 for row in group if row.get('pool_rank') is not None)
        payload['pool_headroom_rrf_miss@100'] = sum(
            1 for row in group if row.get('pool_rank') is not None and not row['rrf_hit@100']
        )
        output.append(payload)
    return output


def query_columns(ks: Sequence[int]) -> list[str]:
    columns = [
        'surface',
        'budget',
        'query_id',
        'family',
        'query_hash_split',
        'family_balanced_fold5',
        'b8c_policy',
        'b8d_policy',
        'm6e_rank',
        'rrf_rank',
        'b8c_rank',
        'b8d_rank',
        'pool_rank',
        'categories',
    ]
    for policy in ('m6e', 'rrf', 'b8c', 'b8d'):
        for k in ks:
            columns.append(f'{policy}_hit@{k}')
    for k in ks:
        columns.extend(
            [
                f'rrf_delta_vs_m6e@{k}',
                f'b8c_delta_vs_rrf@{k}',
                f'b8d_delta_vs_rrf@{k}',
            ],
        )
    return columns


def metric_columns(group_keys: Sequence[str], ks: Sequence[int]) -> list[str]:
    columns = list(group_keys) + ['queries']
    for policy in ('m6e', 'rrf', 'b8c', 'b8d'):
        columns.append(f'{policy}_rank_mean')
        for k in ks:
            columns.append(f'{policy}_hit@{k}')
    for k in ks:
        columns.extend(
            [
                f'rrf_delta_vs_m6e@{k}',
                f'b8c_delta_vs_rrf@{k}',
                f'b8d_delta_vs_rrf@{k}',
                f'rrf_gain_vs_m6e@{k}',
                f'rrf_loss_vs_m6e@{k}',
                f'b8c_gain_vs_rrf@{k}',
                f'b8c_loss_vs_rrf@{k}',
                f'b8d_gain_vs_rrf@{k}',
                f'b8d_loss_vs_rrf@{k}',
            ],
        )
    columns.extend(['pool_has_positive', 'pool_headroom_rrf_miss@100'])
    return columns


def main() -> int:
    args = parse_args()
    if int(args.example_limit) <= 0:
        raise ValueError('--example-limit must be positive')
    ks = parse_ks(str(args.ks))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_balanced_manifest(args.balanced_query_manifest)
    weights = load_model_weights(args.b8d_model_weights)

    query_rows_out: list[dict[str, Any]] = []
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    category_counts: Counter[str] = Counter()
    row_count = 0
    query_count = 0
    for query_rows in iter_query_groups(args.feature_table):
        row, records, _b8c_name, _b8d_name = build_query_transition(
            query_rows=query_rows,
            manifest=manifest,
            weights=weights,
            ks=ks,
        )
        query_rows_out.append(row)
        cats = str(row['categories']).split(',')
        category_counts.update(f'{row["surface"]}:{cat}' for cat in cats)
        for cat in cats:
            if cat == 'stable_no_transition_100':
                continue
            if len(examples[cat]) < int(args.example_limit):
                examples[cat].append(make_example(cat, row, records))
        query_count += 1
        row_count += len(query_rows)
        if int(args.progress_queries) > 0 and query_count % int(args.progress_queries) == 0:
            print(
                json.dumps(
                    {
                        'phase': 'audit',
                        'queries': query_count,
                        'rows': row_count,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    write_tsv(
        args.output_dir / 'b9_query_transition_table.tsv',
        query_rows_out,
        query_columns(ks),
    )

    surface_summary = group_metrics(query_rows_out, group_keys=['surface'], ks=ks)
    split_summary = group_metrics(query_rows_out, group_keys=['surface', 'query_hash_split'], ks=ks)
    fold_summary = group_metrics(query_rows_out, group_keys=['surface', 'family_balanced_fold5'], ks=ks)
    family_summary = group_metrics(query_rows_out, group_keys=['surface', 'family'], ks=ks)
    write_tsv(
        args.output_dir / 'b9_surface_transition_summary.tsv',
        surface_summary,
        metric_columns(['surface'], ks),
    )
    write_tsv(
        args.output_dir / 'b9_split_transition_summary.tsv',
        split_summary,
        metric_columns(['surface', 'query_hash_split'], ks),
    )
    write_tsv(
        args.output_dir / 'b9_fold_transition_summary.tsv',
        fold_summary,
        metric_columns(['surface', 'family_balanced_fold5'], ks),
    )
    write_tsv(
        args.output_dir / 'b9_family_transition_summary.tsv',
        family_summary,
        metric_columns(['surface', 'family'], ks),
    )

    category_rows = [
        {
            'surface': key.split(':', 1)[0],
            'category': key.split(':', 1)[1],
            'queries': count,
        }
        for key, count in sorted(category_counts.items())
    ]
    write_tsv(
        args.output_dir / 'b9_transition_category_counts.tsv',
        category_rows,
        ['surface', 'category', 'queries'],
    )
    examples_path = args.output_dir / 'b9_transition_examples.jsonl'
    with examples_path.open('w', encoding='utf-8') as handle:
        for cat in sorted(examples):
            for payload in examples[cat]:
                handle.write(json.dumps(payload, sort_keys=True) + '\n')

    worst_b8d = sorted(
        [
            row
            for row in family_summary
            if int(row['queries']) >= 20
        ],
        key=lambda row: (
            float(row['b8d_delta_vs_rrf@100']),
            float(row['rrf_delta_vs_m6e@100']),
            -int(row['queries']),
            row['surface'],
            row['family'],
        ),
    )[:12]
    worst_rrf = sorted(
        [
            row
            for row in family_summary
            if int(row['queries']) >= 20
        ],
        key=lambda row: (
            float(row['rrf_delta_vs_m6e@100']),
            float(row['b8d_delta_vs_rrf@100']),
            -int(row['queries']),
            row['surface'],
            row['family'],
        ),
    )[:12]

    summary = {
        'b8d_model_weights': str(args.b8d_model_weights),
        'balanced_query_manifest': str(args.balanced_query_manifest),
        'candidate_rows': row_count,
        'category_counts_tsv': str(args.output_dir / 'b9_transition_category_counts.tsv'),
        'example_limit': int(args.example_limit),
        'examples_jsonl': str(examples_path),
        'family_summary_tsv': str(args.output_dir / 'b9_family_transition_summary.tsv'),
        'feature_table': str(args.feature_table),
        'fold_summary_tsv': str(args.output_dir / 'b9_fold_transition_summary.tsv'),
        'ks': ks,
        'queries': query_count,
        'query_transition_table': str(args.output_dir / 'b9_query_transition_table.tsv'),
        'schema_version': 1,
        'split_summary_tsv': str(args.output_dir / 'b9_split_transition_summary.tsv'),
        'surface_summary': surface_summary,
        'surface_summary_tsv': str(args.output_dir / 'b9_surface_transition_summary.tsv'),
        'worst_b8d_families': worst_b8d,
        'worst_rrf_families': worst_rrf,
    }
    summary_path = args.output_dir / 'b9_transition_audit_summary.json'
    write_json(summary_path, summary)

    md_lines = [
        '# QA M7 Stage2 B9 Transition Audit',
        '',
        'No training was performed.',
        '',
        f'feature_table = `{args.feature_table}`',
        f'b8d_model_weights = `{args.b8d_model_weights}`',
        f'queries = {query_count}',
        f'candidate_rows = {row_count}',
        '',
        '## Surface Summary',
        '',
        '| surface | m6e@100 | rrf@100 | b8c@100 | b8d@100 | rrf delta vs m6e@100 | b8c delta vs rrf@100 | b8d delta vs rrf@100 | pool headroom rrf miss@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in surface_summary:
        md_lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    f'{float(row["m6e_hit@100"]):.6f}',
                    f'{float(row["rrf_hit@100"]):.6f}',
                    f'{float(row["b8c_hit@100"]):.6f}',
                    f'{float(row["b8d_hit@100"]):.6f}',
                    f'{float(row["rrf_delta_vs_m6e@100"]):+.6f}',
                    f'{float(row["b8c_delta_vs_rrf@100"]):+.6f}',
                    f'{float(row["b8d_delta_vs_rrf@100"]):+.6f}',
                    str(row['pool_headroom_rrf_miss@100']),
                ],
            )
            + ' |',
        )
    md_lines.extend(
        [
            '',
            '## Worst B8d Families',
            '',
            '| surface | family | queries | rrf delta vs m6e@100 | b8d delta vs rrf@100 | b8d loss vs rrf@100 | pool headroom rrf miss@100 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in worst_b8d[:8]:
        md_lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    str(row['family']),
                    str(row['queries']),
                    f'{float(row["rrf_delta_vs_m6e@100"]):+.6f}',
                    f'{float(row["b8d_delta_vs_rrf@100"]):+.6f}',
                    str(row['b8d_loss_vs_rrf@100']),
                    str(row['pool_headroom_rrf_miss@100']),
                ],
            )
            + ' |',
        )
    md_lines.extend(
        [
            '',
            '## Worst RRF Families',
            '',
            '| surface | family | queries | rrf delta vs m6e@100 | rrf gain vs m6e@100 | rrf loss vs m6e@100 | pool headroom rrf miss@100 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in worst_rrf[:8]:
        md_lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    str(row['family']),
                    str(row['queries']),
                    f'{float(row["rrf_delta_vs_m6e@100"]):+.6f}',
                    str(row['rrf_gain_vs_m6e@100']),
                    str(row['rrf_loss_vs_m6e@100']),
                    str(row['pool_headroom_rrf_miss@100']),
                ],
            )
            + ' |',
        )
    (args.output_dir / 'b9_transition_audit_summary.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )

    print(
        json.dumps(
            {
                'candidate_rows': row_count,
                'queries': query_count,
                'summary': str(summary_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
