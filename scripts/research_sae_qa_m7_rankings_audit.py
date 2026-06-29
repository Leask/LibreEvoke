#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_KS = (20, 50, 100, 200, 500, 1000)
BUCKETS = (
    (1, 20, '1-20'),
    (21, 50, '21-50'),
    (51, 100, '51-100'),
    (101, 200, '101-200'),
    (201, 500, '201-500'),
    (501, 1000, '501-1000'),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M6E/M7F/M7I full-corpus QA rankings for Stage2.',
    )
    parser.add_argument(
        '--ranking',
        action='append',
        required=True,
        help='Ranking spec: profile:surface:/path/to/m110_full_corpus_rankings.jsonl',
    )
    parser.add_argument(
        '--surface-root',
        action='append',
        default=[],
        help='Optional family source spec: surface:/path/to/candidate_root',
    )
    parser.add_argument('--source', default='sae')
    parser.add_argument('--anchor-profile', default='m6e')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ks', default=','.join(str(k) for k in DEFAULT_KS))
    parser.add_argument('--top-docs-limit', type=int, default=0)
    return parser.parse_args()


def parse_colon_spec(raw: str, expected: int) -> list[str]:
    parts = raw.split(':', expected - 1)
    if len(parts) != expected or any(part == '' for part in parts):
        raise ValueError(f'invalid spec: {raw!r}')
    return parts


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ranking_doc_ids(row: dict[str, Any], source: str) -> list[str]:
    values = row.get(source)
    if values is None:
        raise KeyError(f'row {row.get("query_id")} missing ranking source {source!r}')
    return [str(item[0]) for item in values]


def first_positive_rank(doc_ids: list[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(doc_ids, start=1):
        if doc_id in relevant:
            return index
    return None


def rank_bucket(rank: int | None) -> str:
    if rank is None:
        return '>1000/missing'
    for lo, hi, label in BUCKETS:
        if lo <= rank <= hi:
            return label
    return '>1000/missing'


def family_from_query_id(query_id: str) -> str:
    if ':q:' in query_id:
        return query_id.split(':q:', 1)[0]
    parts = query_id.split(':')
    if len(parts) >= 3:
        return ':'.join(parts[:-1])
    return query_id


def load_surface_family_maps(specs: list[str]) -> dict[str, dict[str, str]]:
    output: dict[str, dict[str, str]] = {}
    for raw in specs:
        surface, root_text = parse_colon_spec(raw, 2)
        root = Path(root_text)
        path = root / 'candidate_rows.jsonl'
        counters: dict[str, Counter[str]] = defaultdict(Counter)
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                query_id = str(row.get('query_id') or '')
                family = str(row.get('source_family') or '')
                if query_id and family:
                    counters[query_id][family] += 1
        output[surface] = {
            query_id: counts.most_common(1)[0][0]
            for query_id, counts in counters.items()
            if counts
        }
    return output


def load_rankings(
    specs: list[str],
    *,
    source: str,
) -> tuple[dict[str, dict[str, dict[str, dict[str, Any]]]], list[str], list[str]]:
    data: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
    profiles: set[str] = set()
    surfaces: set[str] = set()
    for raw in specs:
        profile, surface, path_text = parse_colon_spec(raw, 3)
        path = Path(path_text)
        if not path.is_file():
            raise FileNotFoundError(path)
        profiles.add(profile)
        surfaces.add(surface)
        rows: dict[str, dict[str, Any]] = {}
        for row in read_jsonl(path):
            query_id = str(row['query_id'])
            relevant = {str(value) for value in row.get('relevant') or []}
            doc_ids = ranking_doc_ids(row, source)
            rows[query_id] = {
                'query_id': query_id,
                'query_text': row.get('query_text') or '',
                'relevant': relevant,
                'doc_ids': doc_ids,
                'first_positive_rank': first_positive_rank(doc_ids, relevant),
            }
        data[surface][profile] = rows
    return data, sorted(profiles), sorted(surfaces)


def mean_or_zero(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def profile_metrics(rows: dict[str, dict[str, Any]], ks: list[int]) -> dict[str, Any]:
    ranks = [row['first_positive_rank'] for row in rows.values()]
    output: dict[str, Any] = {'queries': len(ranks)}
    for k in ks:
        output[f'hit@{k}'] = sum(
            1 for rank in ranks if rank is not None and rank <= k
        ) / max(1, len(ranks))
        output[f'hit_count@{k}'] = sum(
            1 for rank in ranks if rank is not None and rank <= k
        )
    output['missing_count'] = sum(1 for rank in ranks if rank is None)
    finite = [float(rank) for rank in ranks if rank is not None]
    output['first_positive_rank_mean'] = mean_or_zero(finite)
    return output


def union_metrics(
    rows_by_profile: dict[str, dict[str, dict[str, Any]]],
    profiles: list[str],
    query_ids: list[str],
    ks: list[int],
) -> dict[str, Any]:
    output: dict[str, Any] = {'queries': len(query_ids), 'profiles': profiles}
    for k in ks:
        hits = 0
        unique_counts: list[int] = []
        source_hit_counts = Counter()
        oracle_profile_counts = Counter()
        for query_id in query_ids:
            relevant = set()
            union_docs: set[str] = set()
            best_profile = None
            best_rank = None
            for profile in profiles:
                row = rows_by_profile[profile][query_id]
                relevant = set(row['relevant'])
                union_docs.update(row['doc_ids'][:k])
                rank = row['first_positive_rank']
                if rank is not None and rank <= k:
                    source_hit_counts[profile] += 1
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_profile = profile
            if union_docs & relevant:
                hits += 1
            if best_profile is not None:
                oracle_profile_counts[best_profile] += 1
            unique_counts.append(len(union_docs))
        output[f'union_hit@{k}'] = hits / max(1, len(query_ids))
        output[f'union_hit_count@{k}'] = hits
        output[f'oracle_hit@{k}'] = hits / max(1, len(query_ids))
        output[f'unique_candidates_mean@{k}'] = mean_or_zero(
            [float(value) for value in unique_counts],
        )
        output[f'unique_candidates_max@{k}'] = max(unique_counts) if unique_counts else 0
        output[f'source_hit_counts@{k}'] = dict(sorted(source_hit_counts.items()))
        output[f'oracle_best_profile_counts@{k}'] = dict(
            sorted(oracle_profile_counts.items()),
        )
    return output


def paired_metrics(
    anchor_rows: dict[str, dict[str, Any]],
    candidate_rows: dict[str, dict[str, Any]],
    query_ids: list[str],
    ks: list[int],
) -> dict[str, Any]:
    output: dict[str, Any] = {'queries': len(query_ids)}
    for k in ks:
        gain = 0
        loss = 0
        both_hit = 0
        both_miss = 0
        for query_id in query_ids:
            base_rank = anchor_rows[query_id]['first_positive_rank']
            cand_rank = candidate_rows[query_id]['first_positive_rank']
            base_hit = base_rank is not None and base_rank <= k
            cand_hit = cand_rank is not None and cand_rank <= k
            if cand_hit and not base_hit:
                gain += 1
            elif base_hit and not cand_hit:
                loss += 1
            elif base_hit and cand_hit:
                both_hit += 1
            else:
                both_miss += 1
        output[f'gain@{k}'] = gain
        output[f'loss@{k}'] = loss
        output[f'net@{k}'] = gain - loss
        output[f'both_hit@{k}'] = both_hit
        output[f'both_miss@{k}'] = both_miss
    return output


def common_query_ids(rows_by_profile: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    sets = [set(rows) for rows in rows_by_profile.values()]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(str(row.get(column, '')) for column in columns) + '\n')


def main() -> int:
    args = parse_args()
    ks = [int(value) for value in str(args.ks).split(',') if value.strip()]
    if not ks:
        raise ValueError('no --ks values provided')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    family_maps = load_surface_family_maps(list(args.surface_root))
    data, profiles, surfaces = load_rankings(list(args.ranking), source=str(args.source))
    if args.anchor_profile not in profiles:
        raise ValueError(f'anchor profile {args.anchor_profile!r} not in {profiles}')

    profile_summary: dict[str, Any] = {}
    union_summary: dict[str, Any] = {}
    paired_summary: dict[str, Any] = {}
    transition_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    per_query_path = args.output_dir / 'per_query_profiles.jsonl'

    with per_query_path.open('w', encoding='utf-8') as per_query_handle:
        for surface in surfaces:
            rows_by_profile = data[surface]
            missing_profiles = sorted(set(profiles) - set(rows_by_profile))
            if missing_profiles:
                raise ValueError(f'{surface} missing profiles {missing_profiles}')
            query_ids = common_query_ids(rows_by_profile)
            family_map = family_maps.get(surface, {})
            profile_summary[surface] = {
                profile: profile_metrics(
                    {query_id: rows[query_id] for query_id in query_ids},
                    ks,
                )
                for profile, rows in sorted(rows_by_profile.items())
            }
            union_summary[surface] = union_metrics(
                rows_by_profile,
                profiles,
                query_ids,
                ks,
            )
            anchor_rows = rows_by_profile[args.anchor_profile]
            paired_summary[surface] = {}
            for profile in profiles:
                if profile == args.anchor_profile:
                    continue
                paired_summary[surface][profile] = paired_metrics(
                    anchor_rows,
                    rows_by_profile[profile],
                    query_ids,
                    ks,
                )

            family_to_queries: dict[str, list[str]] = defaultdict(list)
            for query_id in query_ids:
                family = family_map.get(query_id) or family_from_query_id(query_id)
                family_to_queries[family].append(query_id)
                payload = {
                    'surface': surface,
                    'query_id': query_id,
                    'family': family,
                    'profiles': {},
                }
                for profile in profiles:
                    row = rows_by_profile[profile][query_id]
                    profile_payload: dict[str, Any] = {
                        'first_positive_rank': row['first_positive_rank'],
                        'rank_bucket': rank_bucket(row['first_positive_rank']),
                    }
                    for k in ks:
                        rank = row['first_positive_rank']
                        profile_payload[f'hit@{k}'] = bool(
                            rank is not None and rank <= k,
                        )
                    if args.top_docs_limit > 0:
                        profile_payload['top_doc_ids'] = row['doc_ids'][
                            : int(args.top_docs_limit)
                        ]
                    payload['profiles'][profile] = profile_payload
                per_query_handle.write(json.dumps(payload, sort_keys=True) + '\n')

            for profile in profiles:
                if profile == args.anchor_profile:
                    continue
                counter = Counter()
                for query_id in query_ids:
                    base_bucket = rank_bucket(
                        rows_by_profile[args.anchor_profile][query_id][
                            'first_positive_rank'
                        ],
                    )
                    cand_bucket = rank_bucket(
                        rows_by_profile[profile][query_id]['first_positive_rank'],
                    )
                    family = family_map.get(query_id) or family_from_query_id(query_id)
                    counter[(family, base_bucket, cand_bucket)] += 1
                for (family, base_bucket, cand_bucket), count in sorted(counter.items()):
                    transition_rows.append(
                        {
                            'surface': surface,
                            'candidate_profile': profile,
                            'family': family,
                            'anchor_bucket': base_bucket,
                            'candidate_bucket': cand_bucket,
                            'queries': count,
                        },
                    )

            for family, family_query_ids in sorted(family_to_queries.items()):
                row: dict[str, Any] = {
                    'surface': surface,
                    'family': family,
                    'queries': len(family_query_ids),
                }
                for profile in profiles:
                    metrics = profile_metrics(
                        {
                            query_id: rows_by_profile[profile][query_id]
                            for query_id in family_query_ids
                        },
                        ks,
                    )
                    for k in ks:
                        row[f'{profile}_hit@{k}'] = metrics[f'hit@{k}']
                family_union = union_metrics(
                    rows_by_profile,
                    profiles,
                    family_query_ids,
                    ks,
                )
                for k in ks:
                    row[f'union_hit@{k}'] = family_union[f'union_hit@{k}']
                    row[f'union_unique_candidates_mean@{k}'] = family_union[
                        f'unique_candidates_mean@{k}'
                    ]
                family_rows.append(row)

    summary = {
        'schema_version': 1,
        'source': str(args.source),
        'anchor_profile': str(args.anchor_profile),
        'profiles': profiles,
        'surfaces': surfaces,
        'ks': ks,
        'profile_summary': profile_summary,
        'union_summary': union_summary,
        'paired_summary': paired_summary,
        'per_query_profiles': str(per_query_path),
        'rank_bucket_transition_tsv': str(args.output_dir / 'rank_bucket_transition.tsv'),
        'family_summary_tsv': str(args.output_dir / 'family_summary.tsv'),
    }
    (args.output_dir / 'qa_m7_stage2_union_audit_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )

    transition_columns = [
        'surface',
        'candidate_profile',
        'family',
        'anchor_bucket',
        'candidate_bucket',
        'queries',
    ]
    write_tsv(
        args.output_dir / 'rank_bucket_transition.tsv',
        transition_rows,
        transition_columns,
    )

    family_columns = ['surface', 'family', 'queries']
    for profile in profiles:
        for k in ks:
            family_columns.append(f'{profile}_hit@{k}')
    for k in ks:
        family_columns.append(f'union_hit@{k}')
        family_columns.append(f'union_unique_candidates_mean@{k}')
    write_tsv(args.output_dir / 'family_summary.tsv', family_rows, family_columns)

    md_lines = [
        '# Qa M7 Stage2 Union Audit',
        '',
        f'source = `{args.source}`',
        f'anchor = `{args.anchor_profile}`',
        '',
        '## Surface Summary',
        '',
    ]
    for surface in surfaces:
        md_lines.append(f'### {surface}')
        md_lines.append('')
        md_lines.append('| profile | ' + ' | '.join(f'hit@{k}' for k in ks) + ' |')
        md_lines.append('| --- | ' + ' | '.join('---:' for _ in ks) + ' |')
        for profile in profiles:
            metrics = profile_summary[surface][profile]
            values = ' | '.join(f'{metrics[f"hit@{k}"]:.6f}' for k in ks)
            md_lines.append(f'| {profile} | {values} |')
        union = union_summary[surface]
        values = ' | '.join(f'{union[f"union_hit@{k}"]:.6f}' for k in ks)
        md_lines.append(f'| union({"+".join(profiles)}) | {values} |')
        md_lines.append('')
        md_lines.append('| K | union unique candidates mean | union unique candidates max |')
        md_lines.append('| ---: | ---: | ---: |')
        for k in ks:
            md_lines.append(
                f'| {k} | {union[f"unique_candidates_mean@{k}"]:.2f} | '
                f'{union[f"unique_candidates_max@{k}"]} |',
            )
        md_lines.append('')
    (args.output_dir / 'qa_m7_stage2_union_audit.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )

    print(
        json.dumps(
            {
                'summary': str(
                    args.output_dir / 'qa_m7_stage2_union_audit_summary.json',
                ),
                'surfaces': surfaces,
                'profiles': profiles,
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
