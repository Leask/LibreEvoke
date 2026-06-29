#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_PROFILES = ('m6e', 'm7f', 'm7i')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build QA M7 Stage2 B8 supervised/calibrated feature table and '
            'split manifest. No training is performed.'
        ),
    )
    parser.add_argument(
        '--ranking',
        action='append',
        required=True,
        help='Ranking spec: profile:surface:/path/to/m110_full_corpus_rankings.jsonl',
    )
    parser.add_argument(
        '--candidate-root',
        action='append',
        required=True,
        help='Candidate root spec: surface:budget:/path/to/candidate_root',
    )
    parser.add_argument('--per-query-profiles', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--source', default='sae')
    parser.add_argument('--anchor-profile', default='m6e')
    parser.add_argument('--max-candidates-per-query', type=int, default=0)
    parser.add_argument('--sample-rows', type=int, default=2000)
    return parser.parse_args()


def parse_colon_spec(raw: str, expected: int) -> list[str]:
    parts = raw.split(':', expected - 1)
    if len(parts) != expected or any(part == '' for part in parts):
        raise ValueError(f'invalid spec: {raw!r}')
    return parts


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def stable_int(*parts: str) -> int:
    digest = hashlib.sha1('\x1f'.join(parts).encode('utf-8')).hexdigest()
    return int(digest[:16], 16)


def hash_split(value: int) -> str:
    bucket = value % 100
    if bucket < 80:
        return 'train'
    if bucket < 90:
        return 'val'
    return 'test'


def ranking_items(row: dict[str, Any], source: str) -> list[tuple[str, float]]:
    values = row.get(source)
    if values is None:
        raise KeyError(f'row {row.get("query_id")} missing ranking source {source!r}')
    return [(str(item[0]), float(item[1])) for item in values]


def score_stats(scores: Sequence[float]) -> tuple[float, float]:
    if not scores:
        return 0.0, 1.0
    mean = sum(scores) / len(scores)
    var = sum((score - mean) ** 2 for score in scores) / max(1, len(scores))
    std = math.sqrt(var)
    if std <= 1e-12:
        std = 1.0
    return mean, std


def load_rankings(
    specs: Sequence[str],
    *,
    source: str,
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[str], list[str]]:
    data: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    profiles: set[str] = set()
    surfaces: set[str] = set()
    for raw in specs:
        profile, surface, path_text = parse_colon_spec(raw, 3)
        path = Path(path_text)
        if not path.is_file():
            raise FileNotFoundError(path)
        profiles.add(profile)
        surfaces.add(surface)
        for row in iter_jsonl(path):
            query_id = str(row['query_id'])
            items = ranking_items(row, source)
            rank_by_doc: dict[str, int] = {}
            score_by_doc: dict[str, float] = {}
            doc_ids: list[str] = []
            scores: list[float] = []
            for rank, (doc_id, score) in enumerate(items, start=1):
                if doc_id in rank_by_doc:
                    continue
                rank_by_doc[doc_id] = rank
                score_by_doc[doc_id] = score
                doc_ids.append(doc_id)
                scores.append(score)
            mean, std = score_stats(scores)
            data[surface].setdefault(query_id, {})[profile] = {
                'doc_ids': doc_ids,
                'rank_by_doc': rank_by_doc,
                'score_by_doc': score_by_doc,
                'score_mean': mean,
                'score_std': std,
            }
    return data, sorted(profiles), sorted(surfaces)


def load_query_profiles(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    output: dict[tuple[str, str], dict[str, Any]] = {}
    for row in iter_jsonl(path):
        surface = str(row['surface'])
        query_id = str(row['query_id'])
        profiles = row.get('profiles') or {}
        output[(surface, query_id)] = {
            'family': str(row.get('family') or 'unknown'),
            'm6e_first_positive_rank': (
                profiles.get('m6e', {}).get('first_positive_rank')
                if isinstance(profiles.get('m6e'), dict)
                else None
            ),
            'm6e_hit@20': (
                profiles.get('m6e', {}).get('hit@20')
                if isinstance(profiles.get('m6e'), dict)
                else None
            ),
            'm6e_hit@50': (
                profiles.get('m6e', {}).get('hit@50')
                if isinstance(profiles.get('m6e'), dict)
                else None
            ),
            'm6e_hit@100': (
                profiles.get('m6e', {}).get('hit@100')
                if isinstance(profiles.get('m6e'), dict)
                else None
            ),
        }
    return output


def format_value(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, bool):
        return '1' if value else '0'
    if isinstance(value, float):
        return f'{value:.8g}'
    return str(value)


def write_tsv_row(handle: Any, columns: Sequence[str], row: dict[str, Any]) -> None:
    handle.write('\t'.join(format_value(row.get(column)) for column in columns) + '\n')


def profile_doc_features(
    doc_id: str,
    query_rankings: dict[str, dict[str, Any]],
    profiles: Sequence[str],
) -> tuple[dict[str, Any], int, str | None, int | None, str | None]:
    row: dict[str, Any] = {}
    hits: list[tuple[int, str]] = []
    best_score_z: tuple[float, str] | None = None
    for profile in profiles:
        payload = query_rankings[profile]
        rank = payload['rank_by_doc'].get(doc_id)
        score = payload['score_by_doc'].get(doc_id)
        score_z = None
        reciprocal_rank = 0.0
        rank_pct = None
        if rank is not None:
            rank = int(rank)
            reciprocal_rank = 1.0 / rank
            rank_pct = rank / max(1, len(payload['doc_ids']))
            hits.append((rank, profile))
        if score is not None:
            score = float(score)
            score_z = (score - float(payload['score_mean'])) / float(payload['score_std'])
            if best_score_z is None or score_z > best_score_z[0]:
                best_score_z = (score_z, profile)
        row[f'{profile}_rank'] = rank
        row[f'{profile}_rank_pct'] = rank_pct
        row[f'{profile}_reciprocal_rank'] = reciprocal_rank
        row[f'{profile}_score'] = score
        row[f'{profile}_score_z'] = score_z
        row[f'{profile}_in_top20'] = bool(rank is not None and rank <= 20)
        row[f'{profile}_in_top100'] = bool(rank is not None and rank <= 100)
    best_rank_profile = None
    best_rank = None
    if hits:
        best_rank, best_rank_profile = sorted(hits)[0]
    best_score_profile = best_score_z[1] if best_score_z is not None else None
    return row, len(hits), best_rank_profile, best_rank, best_score_profile


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    max_candidates = int(args.max_candidates_per_query)
    rankings, profiles, surfaces = load_rankings(args.ranking, source=str(args.source))
    missing_profiles = sorted(set(DEFAULT_PROFILES) - set(profiles))
    if missing_profiles:
        raise ValueError(f'missing profiles: {missing_profiles}')
    profiles = [profile for profile in DEFAULT_PROFILES if profile in profiles]
    if str(args.anchor_profile) not in profiles:
        raise ValueError(f'anchor profile not loaded: {args.anchor_profile}')
    query_profiles = load_query_profiles(args.per_query_profiles)

    candidate_roots: list[tuple[str, str, Path]] = []
    for raw in args.candidate_root:
        surface, budget, path_text = parse_colon_spec(raw, 3)
        candidate_roots.append((surface, budget, Path(path_text)))

    feature_columns = [
        'surface',
        'budget',
        'query_id',
        'doc_id',
        'candidate_order_rank',
        'rrf_rank',
        'rrf_score',
        'best_profile_score_raw',
        'profile_support_count',
        'best_rank_profile',
        'best_rank',
        'best_score_z_profile',
        'm6e_rank_minus_best_rank',
        'm6e_in_top100',
        'rrf_in_top20',
        'rrf_in_top50',
        'rrf_in_top100',
    ]
    for profile in profiles:
        feature_columns.extend(
            [
                f'{profile}_rank',
                f'{profile}_rank_pct',
                f'{profile}_reciprocal_rank',
                f'{profile}_score',
                f'{profile}_score_z',
                f'{profile}_in_top20',
                f'{profile}_in_top100',
            ],
        )
    target_columns = [
        'label',
        'query_m6e_first_positive_rank_target',
        'query_m6e_hit@20_target',
        'query_m6e_hit@50_target',
        'query_m6e_hit@100_target',
    ]
    split_columns = [
        'family_audit_only',
        'query_hash_mod100',
        'query_hash_split',
        'query_hash_fold5',
        'family_hash_fold5',
        'surface_holdout_group',
    ]
    columns = feature_columns + target_columns + split_columns

    feature_path = args.output_dir / 'b8_candidate_feature_table.tsv.gz'
    manifest_path = args.output_dir / 'b8_query_split_manifest.tsv'
    sample_path = args.output_dir / 'b8_candidate_feature_table_sample.tsv'
    summary: dict[str, Any] = {
        'candidate_roots': [],
        'candidate_rows': 0,
        'feature_table': str(feature_path),
        'labels_positive': 0,
        'max_candidates_per_query': max_candidates,
        'query_manifest': str(manifest_path),
        'query_rows': 0,
        'sample_rows': str(sample_path),
        'surfaces': {},
    }
    query_seen: set[tuple[str, str, str]] = set()
    split_counter: Counter[str] = Counter()
    family_fold_counter: Counter[str] = Counter()

    with gzip.open(feature_path, 'wt', encoding='utf-8') as feature_handle:
        feature_handle.write('\t'.join(columns) + '\n')
        with manifest_path.open('w', encoding='utf-8') as manifest_handle:
            manifest_columns = [
                'surface',
                'budget',
                'query_id',
                'family_audit_only',
                'query_hash_mod100',
                'query_hash_split',
                'query_hash_fold5',
                'family_hash_fold5',
                'surface_holdout_group',
                'm6e_first_positive_rank_target',
                'm6e_hit@20_target',
                'm6e_hit@50_target',
                'm6e_hit@100_target',
            ]
            manifest_handle.write('\t'.join(manifest_columns) + '\n')
            with sample_path.open('w', encoding='utf-8') as sample_handle:
                sample_handle.write('\t'.join(columns) + '\n')
                sample_remaining = int(args.sample_rows)
                for surface, budget, root in candidate_roots:
                    candidate_path = root / 'candidate_rows.jsonl'
                    if not candidate_path.is_file():
                        raise FileNotFoundError(candidate_path)
                    root_summary = {
                        'budget': budget,
                        'candidate_root': str(root),
                        'candidate_rows': 0,
                        'labels_positive': 0,
                        'queries': 0,
                        'surface': surface,
                    }
                    for candidate_row in iter_jsonl(candidate_path):
                        query_id = str(candidate_row['query_id'])
                        query_key = (surface, budget, query_id)
                        query_rankings = rankings.get(surface, {}).get(query_id)
                        if query_rankings is None:
                            raise KeyError(f'missing rankings for {surface}/{query_id}')
                        for profile in profiles:
                            if profile not in query_rankings:
                                raise KeyError(
                                    f'missing {profile} ranking for {surface}/{query_id}',
                                )
                        profile_row = query_profiles.get((surface, query_id))
                        if profile_row is None:
                            raise KeyError(f'missing per-query profile for {surface}/{query_id}')
                        family = str(profile_row['family'])
                        query_hash_value = stable_int(surface, query_id)
                        query_hash_mod100 = query_hash_value % 100
                        query_hash_fold5 = query_hash_value % 5
                        family_hash_fold5 = stable_int(surface, family) % 5
                        split = hash_split(query_hash_value)
                        manifest_row = {
                            'surface': surface,
                            'budget': budget,
                            'query_id': query_id,
                            'family_audit_only': family,
                            'query_hash_mod100': query_hash_mod100,
                            'query_hash_split': split,
                            'query_hash_fold5': query_hash_fold5,
                            'family_hash_fold5': family_hash_fold5,
                            'surface_holdout_group': surface,
                            'm6e_first_positive_rank_target': profile_row.get(
                                'm6e_first_positive_rank',
                            ),
                            'm6e_hit@20_target': profile_row.get('m6e_hit@20'),
                            'm6e_hit@50_target': profile_row.get('m6e_hit@50'),
                            'm6e_hit@100_target': profile_row.get('m6e_hit@100'),
                        }
                        if query_key not in query_seen:
                            write_tsv_row(manifest_handle, manifest_columns, manifest_row)
                            query_seen.add(query_key)
                            summary['query_rows'] += 1
                            split_counter[f'{surface}:{budget}:{split}'] += 1
                            family_fold_counter[
                                f'{surface}:{budget}:fold{family_hash_fold5}'
                            ] += 1

                        doc_ids = [str(value) for value in candidate_row['candidate_doc_ids']]
                        labels = [float(value) for value in candidate_row.get('labels') or []]
                        rrf_scores = [
                            float(value) for value in candidate_row.get('bm25_scores') or []
                        ]
                        best_scores = [
                            float(value) for value in candidate_row.get('dense_scores') or []
                        ]
                        if not (len(doc_ids) == len(labels) == len(rrf_scores) == len(best_scores)):
                            raise ValueError(f'candidate row length mismatch: {surface}/{query_id}')
                        order = sorted(range(len(doc_ids)), key=lambda i: (-rrf_scores[i], i))
                        rrf_rank_by_index = {
                            index: rank for rank, index in enumerate(order, start=1)
                        }
                        limit = len(doc_ids)
                        if max_candidates > 0:
                            limit = min(limit, max_candidates)
                        for index in range(limit):
                            doc_id = doc_ids[index]
                            profile_features, support_count, best_rank_profile, best_rank, best_score_profile = profile_doc_features(
                                doc_id,
                                query_rankings,
                                profiles,
                            )
                            m6e_rank = profile_features.get('m6e_rank')
                            m6e_rank_minus_best = (
                                int(m6e_rank) - int(best_rank)
                                if m6e_rank is not None and best_rank is not None
                                else None
                            )
                            rrf_rank = int(rrf_rank_by_index[index])
                            row = {
                                'surface': surface,
                                'budget': budget,
                                'query_id': query_id,
                                'doc_id': doc_id,
                                'candidate_order_rank': index + 1,
                                'rrf_rank': rrf_rank,
                                'rrf_score': rrf_scores[index],
                                'best_profile_score_raw': best_scores[index],
                                'profile_support_count': support_count,
                                'best_rank_profile': best_rank_profile,
                                'best_rank': best_rank,
                                'best_score_z_profile': best_score_profile,
                                'm6e_rank_minus_best_rank': m6e_rank_minus_best,
                                'm6e_in_top100': bool(
                                    m6e_rank is not None and int(m6e_rank) <= 100,
                                ),
                                'rrf_in_top20': rrf_rank <= 20,
                                'rrf_in_top50': rrf_rank <= 50,
                                'rrf_in_top100': rrf_rank <= 100,
                                **profile_features,
                                'label': labels[index] > 0.0,
                                'query_m6e_first_positive_rank_target': profile_row.get(
                                    'm6e_first_positive_rank',
                                ),
                                'query_m6e_hit@20_target': profile_row.get('m6e_hit@20'),
                                'query_m6e_hit@50_target': profile_row.get('m6e_hit@50'),
                                'query_m6e_hit@100_target': profile_row.get('m6e_hit@100'),
                                **manifest_row,
                            }
                            write_tsv_row(feature_handle, columns, row)
                            if sample_remaining > 0:
                                write_tsv_row(sample_handle, columns, row)
                                sample_remaining -= 1
                            root_summary['candidate_rows'] += 1
                            root_summary['labels_positive'] += int(labels[index] > 0.0)
                            summary['candidate_rows'] += 1
                            summary['labels_positive'] += int(labels[index] > 0.0)
                        root_summary['queries'] += 1
                    summary['candidate_roots'].append(root_summary)
                    surface_summary = summary['surfaces'].setdefault(
                        surface,
                        {'candidate_rows': 0, 'labels_positive': 0, 'queries': 0},
                    )
                    surface_summary['candidate_rows'] += root_summary['candidate_rows']
                    surface_summary['labels_positive'] += root_summary['labels_positive']
                    surface_summary['queries'] += root_summary['queries']

    schema = {
        'audit_only_columns': [
            'family_audit_only',
            'query_m6e_first_positive_rank_target',
            'query_m6e_hit@20_target',
            'query_m6e_hit@50_target',
            'query_m6e_hit@100_target',
        ],
        'feature_columns': feature_columns,
        'schema_version': 1,
        'split_columns': split_columns,
        'target_columns': target_columns,
    }
    write_json(args.output_dir / 'b8_feature_table_schema.json', schema)
    summary['query_split_counts'] = dict(sorted(split_counter.items()))
    summary['family_fold_counts'] = dict(sorted(family_fold_counter.items()))
    summary['schema'] = str(args.output_dir / 'b8_feature_table_schema.json')
    summary_path = args.output_dir / 'b8_feature_table_summary.json'
    write_json(summary_path, summary)

    md_lines = [
        '# QA M7 Stage2 B8 Feature Table',
        '',
        'No training was performed.',
        '',
        f'feature_table = `{feature_path}`',
        f'query_manifest = `{manifest_path}`',
        '',
        '| surface | queries | candidate rows | positive labels |',
        '| --- | ---: | ---: | ---: |',
    ]
    for surface, payload in sorted(summary['surfaces'].items()):
        md_lines.append(
            '| '
            + ' | '.join(
                [
                    surface,
                    str(payload['queries']),
                    str(payload['candidate_rows']),
                    str(payload['labels_positive']),
                ],
            )
            + ' |',
        )
    md_lines.extend(
        [
            '',
            '## Split Counts',
            '',
            '| key | queries |',
            '| --- | ---: |',
        ],
    )
    for key, value in sorted(summary['query_split_counts'].items()):
        md_lines.append(f'| {key} | {value} |')
    (args.output_dir / 'b8_feature_table_summary.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'candidate_rows': summary['candidate_rows'],
                'feature_table': str(feature_path),
                'query_rows': summary['query_rows'],
                'summary': str(summary_path),
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
