#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence


DEFAULT_PROFILES = ('m6e', 'm7f', 'm7i')
DEFAULT_BUDGETS = ('B200', 'B400', 'B800')
DEFAULT_FEATURES = (
    'rrf_top1_support_count',
    'rrf_top1_in_anchor_top20',
    'rrf_top1_in_anchor_top100',
    'rrf_top20_anchor_top100_count',
    'rrf_top20_multi_profile_count',
    'rrf_top100_anchor_top100_count',
    'rrf_top100_unique_expansion_count',
    'rrf_top100_multi_profile_count',
    'rrf_top100_mean_support',
    'rank_overlap_m6e_m7f_top100',
    'rank_overlap_m6e_m7i_top100',
    'rank_overlap_m7f_m7i_top100',
    'rank_overlap_min_pair_top100',
    'rank_union_unique_top100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build no-training score-fusion/router feature audit tables for '
            'QA M7 Stage2 budgeted RRF roots.'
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
    parser.add_argument('--paired-query-outcomes', type=Path, required=True)
    parser.add_argument('--policy-family-decisions', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--policy', default='family_delta_guard_20_50_100')
    parser.add_argument('--ranker', default='bm25_scores')
    parser.add_argument('--source', default='sae')
    parser.add_argument('--anchor-profile', default='m6e')
    parser.add_argument('--top-ks', default='20,100')
    parser.add_argument('--min-bucket-queries', type=int, default=50)
    return parser.parse_args()


def parse_colon_spec(raw: str, expected: int) -> list[str]:
    parts = raw.split(':', expected - 1)
    if len(parts) != expected or any(part == '' for part in parts):
        raise ValueError(f'invalid spec: {raw!r}')
    return parts


def parse_ints(raw: str) -> list[int]:
    values = [int(part) for part in raw.split(',') if part.strip()]
    if not values:
        raise ValueError('no integer values provided')
    if any(value <= 0 for value in values):
        raise ValueError(f'integers must be positive: {values}')
    return sorted(set(values))


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_tsv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(str(row.get(column, '')) for column in columns) + '\n')


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def ranking_items(row: dict[str, Any], source: str) -> list[tuple[str, float]]:
    values = row.get(source)
    if values is None:
        raise KeyError(f'row {row.get("query_id")} missing ranking source {source!r}')
    return [(str(item[0]), float(item[1])) for item in values]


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
            for rank, (doc_id, score) in enumerate(items, start=1):
                if doc_id in rank_by_doc:
                    continue
                rank_by_doc[doc_id] = rank
                score_by_doc[doc_id] = score
                doc_ids.append(doc_id)
            data[surface].setdefault(query_id, {})[profile] = {
                'doc_ids': doc_ids,
                'rank_by_doc': rank_by_doc,
                'score_by_doc': score_by_doc,
            }
    return data, sorted(profiles), sorted(surfaces)


def load_paired_outcomes(
    path: Path,
    *,
    ranker: str,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    output: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in iter_jsonl(path):
        if str(row.get('ranker')) != ranker:
            continue
        key = (str(row['surface']), str(row['budget']), str(row['query_id']))
        output[key] = row
    return output


def load_policy_decisions(
    path: Path,
    *,
    policy: str,
    ranker: str,
) -> dict[tuple[str, str, str], bool]:
    output: dict[tuple[str, str, str], bool] = {}
    with path.open(encoding='utf-8') as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            if row['policy'] != policy or row['ranker'] != ranker:
                continue
            key = (row['surface'], row['budget'], row['family'])
            output[key] = bool(int(row['use_candidate']))
    return output


def profile_support(
    doc_id: str,
    query_rankings: dict[str, dict[str, Any]],
    profiles: Sequence[str],
) -> tuple[int, str, int | None]:
    hits: list[tuple[int, str]] = []
    for profile in profiles:
        rank = query_rankings[profile]['rank_by_doc'].get(doc_id)
        if rank is not None:
            hits.append((int(rank), profile))
    if not hits:
        return 0, '', None
    hits = sorted(hits)
    return len(hits), hits[0][1], hits[0][0]


def overlap_count(
    query_rankings: dict[str, dict[str, Any]],
    left: str,
    right: str,
    k: int,
) -> int:
    left_set = set(query_rankings[left]['doc_ids'][:k])
    right_set = set(query_rankings[right]['doc_ids'][:k])
    return len(left_set & right_set)


def bool_text(value: bool) -> str:
    return '1' if value else '0'


def bucket_count(value: int, bins: Sequence[tuple[int, int, str]]) -> str:
    for lo, hi, label in bins:
        if lo <= value <= hi:
            return label
    return f'>{bins[-1][1]}'


def bucket_float(value: float, bins: Sequence[tuple[float, float, str]]) -> str:
    for lo, hi, label in bins:
        if lo <= value < hi:
            return label
    return bins[-1][2] if value >= bins[-1][0] else f'<{bins[0][0]}'


def feature_bucket(feature: str, value: Any) -> str:
    if feature.endswith('_support_count'):
        return str(int(value))
    if feature.endswith('_in_anchor_top20') or feature.endswith('_in_anchor_top100'):
        return bool_text(bool(int(value)))
    if feature in {
        'rrf_top20_anchor_top100_count',
        'rrf_top20_multi_profile_count',
    }:
        return bucket_count(
            int(value),
            (
                (0, 4, '000-004'),
                (5, 9, '005-009'),
                (10, 14, '010-014'),
                (15, 20, '015-020'),
            ),
        )
    if feature in {
        'rrf_top100_anchor_top100_count',
        'rrf_top100_unique_expansion_count',
        'rrf_top100_multi_profile_count',
        'rank_overlap_m6e_m7f_top100',
        'rank_overlap_m6e_m7i_top100',
        'rank_overlap_m7f_m7i_top100',
        'rank_overlap_min_pair_top100',
        'rank_union_unique_top100',
    }:
        return bucket_count(
            int(value),
            (
                (0, 20, '000-020'),
                (21, 40, '021-040'),
                (41, 60, '041-060'),
                (61, 80, '061-080'),
                (81, 100, '081-100'),
                (101, 140, '101-140'),
                (141, 200, '141-200'),
            ),
        )
    if feature == 'rrf_top100_mean_support':
        return bucket_float(
            float(value),
            (
                (0.0, 1.25, '0.00-1.25'),
                (1.25, 1.50, '1.25-1.50'),
                (1.50, 1.75, '1.50-1.75'),
                (1.75, 2.00, '1.75-2.00'),
                (2.00, 3.01, '2.00-3.00'),
            ),
        )
    return str(value)


def mean_or_zero(values: Sequence[float]) -> float:
    return float(mean(values)) if values else 0.0


def build_query_features(
    *,
    surface: str,
    budget: str,
    candidate_row: dict[str, Any],
    query_rankings: dict[str, dict[str, Any]],
    profiles: Sequence[str],
    anchor_profile: str,
) -> dict[str, Any]:
    candidate_doc_ids = [str(value) for value in candidate_row['candidate_doc_ids']]
    rrf_scores = [float(value) for value in candidate_row['bm25_scores']]
    order = sorted(range(len(candidate_doc_ids)), key=lambda i: (-rrf_scores[i], i))
    rrf_ranked_docs = [candidate_doc_ids[index] for index in order]
    rrf_ranked_scores = [rrf_scores[index] for index in order]

    anchor_rank_by_doc = query_rankings[anchor_profile]['rank_by_doc']
    top1_doc = rrf_ranked_docs[0] if rrf_ranked_docs else ''
    top1_support, top1_best_profile, top1_best_rank = profile_support(
        top1_doc,
        query_rankings,
        profiles,
    )

    top20 = rrf_ranked_docs[:20]
    top100 = rrf_ranked_docs[:100]
    support_top20: list[int] = []
    support_top100: list[int] = []
    for doc_id in top20:
        support_top20.append(profile_support(doc_id, query_rankings, profiles)[0])
    for doc_id in top100:
        support_top100.append(profile_support(doc_id, query_rankings, profiles)[0])

    overlap100: dict[str, int] = {}
    for left, right in (('m6e', 'm7f'), ('m6e', 'm7i'), ('m7f', 'm7i')):
        if left in query_rankings and right in query_rankings:
            overlap100[f'rank_overlap_{left}_{right}_top100'] = overlap_count(
                query_rankings,
                left,
                right,
                100,
            )
    union_top100: set[str] = set()
    for profile in profiles:
        union_top100.update(query_rankings[profile]['doc_ids'][:100])

    score_gap_1_20 = (
        rrf_ranked_scores[0] - rrf_ranked_scores[19]
        if len(rrf_ranked_scores) >= 20
        else 0.0
    )
    score_gap_1_100 = (
        rrf_ranked_scores[0] - rrf_ranked_scores[99]
        if len(rrf_ranked_scores) >= 100
        else 0.0
    )

    return {
        'surface': surface,
        'budget': budget,
        'query_id': str(candidate_row['query_id']),
        'rrf_top1_doc_id': top1_doc,
        'rrf_top1_support_count': top1_support,
        'rrf_top1_best_profile': top1_best_profile,
        'rrf_top1_best_rank': top1_best_rank if top1_best_rank is not None else '',
        'rrf_top1_in_anchor_top20': int(
            top1_doc in anchor_rank_by_doc and anchor_rank_by_doc[top1_doc] <= 20,
        ),
        'rrf_top1_in_anchor_top100': int(
            top1_doc in anchor_rank_by_doc and anchor_rank_by_doc[top1_doc] <= 100,
        ),
        'rrf_top20_anchor_top100_count': sum(
            1 for doc_id in top20 if anchor_rank_by_doc.get(doc_id, 1_000_000_000) <= 100
        ),
        'rrf_top20_multi_profile_count': sum(1 for value in support_top20 if value >= 2),
        'rrf_top100_anchor_top100_count': sum(
            1 for doc_id in top100 if anchor_rank_by_doc.get(doc_id, 1_000_000_000) <= 100
        ),
        'rrf_top100_unique_expansion_count': sum(
            1 for doc_id in top100 if anchor_rank_by_doc.get(doc_id, 1_000_000_000) > 100
        ),
        'rrf_top100_multi_profile_count': sum(1 for value in support_top100 if value >= 2),
        'rrf_top100_mean_support': mean_or_zero([float(value) for value in support_top100]),
        'rrf_score_gap_1_20': score_gap_1_20,
        'rrf_score_gap_1_100': score_gap_1_100,
        'rank_overlap_m6e_m7f_top100': overlap100.get('rank_overlap_m6e_m7f_top100', 0),
        'rank_overlap_m6e_m7i_top100': overlap100.get('rank_overlap_m6e_m7i_top100', 0),
        'rank_overlap_m7f_m7i_top100': overlap100.get('rank_overlap_m7f_m7i_top100', 0),
        'rank_overlap_min_pair_top100': min(overlap100.values()) if overlap100 else 0,
        'rank_union_unique_top100': len(union_top100),
    }


def finalize_bucket_rows(
    rows: dict[tuple[str, str, str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for (surface, budget, feature, bucket), stats in sorted(rows.items()):
        queries = max(1, int(stats['queries']))
        baseline_count = int(stats['baseline_hit100_count'])
        rrf_count = int(stats['rrf_hit100_count'])
        output.append(
            {
                'surface': surface,
                'budget': budget,
                'feature': feature,
                'bucket': bucket,
                'queries': int(stats['queries']),
                'policy_use_candidate_rate': stats['policy_use_candidate_count'] / queries,
                'baseline_hit@100': baseline_count / queries,
                'rrf_hit@100': rrf_count / queries,
                'delta_hit@100': (rrf_count - baseline_count) / queries,
                'gain@100': int(stats['gain100_count']),
                'loss@100': int(stats['loss100_count']),
                'gain_rate@100': stats['gain100_count'] / queries,
                'loss_rate@100': stats['loss100_count'] / queries,
            },
        )
    return output


def main() -> int:
    args = parse_args()
    _top_ks = parse_ints(str(args.top_ks))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rankings, profiles, surfaces = load_rankings(args.ranking, source=str(args.source))
    missing_profiles = sorted(set(DEFAULT_PROFILES) - set(profiles))
    if missing_profiles:
        raise ValueError(f'missing default profiles in rankings: {missing_profiles}')
    profiles = [profile for profile in DEFAULT_PROFILES if profile in profiles]
    if str(args.anchor_profile) not in profiles:
        raise ValueError(f'anchor profile not loaded: {args.anchor_profile}')

    paired = load_paired_outcomes(args.paired_query_outcomes, ranker=str(args.ranker))
    decisions = load_policy_decisions(
        args.policy_family_decisions,
        policy=str(args.policy),
        ranker=str(args.ranker),
    )

    candidate_roots: list[tuple[str, str, Path]] = []
    for raw in args.candidate_root:
        surface, budget, path_text = parse_colon_spec(raw, 3)
        candidate_roots.append((surface, budget, Path(path_text)))

    query_feature_path = args.output_dir / 'query_feature_rows.jsonl'
    query_count = 0
    bucket_stats: dict[tuple[str, str, str, str], dict[str, Any]] = defaultdict(
        lambda: {
            'baseline_hit100_count': 0,
            'gain100_count': 0,
            'loss100_count': 0,
            'policy_use_candidate_count': 0,
            'queries': 0,
            'rrf_hit100_count': 0,
        },
    )
    loss_examples: list[dict[str, Any]] = []
    gain_examples: list[dict[str, Any]] = []

    with query_feature_path.open('w', encoding='utf-8') as query_handle:
        for surface, budget, root in candidate_roots:
            candidate_path = root / 'candidate_rows.jsonl'
            if not candidate_path.is_file():
                raise FileNotFoundError(candidate_path)
            for candidate_row in iter_jsonl(candidate_path):
                query_id = str(candidate_row['query_id'])
                paired_row = paired.get((surface, budget, query_id))
                if paired_row is None:
                    raise KeyError(f'missing paired outcome: {(surface, budget, query_id)}')
                family = str(paired_row['family'])
                decision_key = (surface, budget, family)
                if decision_key not in decisions:
                    raise KeyError(f'missing policy decision: {decision_key}')
                query_rankings = rankings[surface].get(query_id)
                if query_rankings is None:
                    raise KeyError(f'missing rankings for {surface}/{query_id}')
                for profile in profiles:
                    if profile not in query_rankings:
                        raise KeyError(f'missing profile {profile} for {surface}/{query_id}')

                feature_row = build_query_features(
                    surface=surface,
                    budget=budget,
                    candidate_row=candidate_row,
                    query_rankings=query_rankings,
                    profiles=profiles,
                    anchor_profile=str(args.anchor_profile),
                )
                baseline_hit100 = bool(paired_row['baseline_hit@100'])
                rrf_hit100 = bool(paired_row['candidate_hit@100'])
                gain100 = rrf_hit100 and not baseline_hit100
                loss100 = baseline_hit100 and not rrf_hit100
                feature_row.update(
                    {
                        'family': family,
                        'baseline_rank': paired_row.get('baseline_rank'),
                        'rrf_rank': paired_row.get('candidate_rank'),
                        'baseline_hit@20': int(bool(paired_row['baseline_hit@20'])),
                        'baseline_hit@50': int(bool(paired_row['baseline_hit@50'])),
                        'baseline_hit@100': int(baseline_hit100),
                        'rrf_hit@20': int(bool(paired_row['candidate_hit@20'])),
                        'rrf_hit@50': int(bool(paired_row['candidate_hit@50'])),
                        'rrf_hit@100': int(rrf_hit100),
                        'rrf_gain@100': int(gain100),
                        'rrf_loss@100': int(loss100),
                        'policy': str(args.policy),
                        'policy_use_candidate': int(decisions[decision_key]),
                    },
                )
                query_handle.write(json.dumps(feature_row, sort_keys=True) + '\n')
                query_count += 1

                for feature in DEFAULT_FEATURES:
                    bucket = feature_bucket(feature, feature_row[feature])
                    stats = bucket_stats[(surface, budget, feature, bucket)]
                    stats['queries'] += 1
                    stats['policy_use_candidate_count'] += int(feature_row['policy_use_candidate'])
                    stats['baseline_hit100_count'] += int(baseline_hit100)
                    stats['rrf_hit100_count'] += int(rrf_hit100)
                    stats['gain100_count'] += int(gain100)
                    stats['loss100_count'] += int(loss100)

                example_payload = {
                    key: feature_row.get(key, '')
                    for key in (
                        'surface',
                        'budget',
                        'query_id',
                        'family',
                        'baseline_rank',
                        'rrf_rank',
                        'rrf_top1_support_count',
                        'rrf_top1_best_profile',
                        'rrf_top20_anchor_top100_count',
                        'rrf_top100_anchor_top100_count',
                        'rrf_top100_unique_expansion_count',
                        'rrf_top100_multi_profile_count',
                        'rank_overlap_min_pair_top100',
                        'policy_use_candidate',
                    )
                }
                if loss100:
                    loss_examples.append(example_payload)
                if gain100:
                    gain_examples.append(example_payload)

    bucket_rows = finalize_bucket_rows(bucket_stats)
    bucket_columns = [
        'surface',
        'budget',
        'feature',
        'bucket',
        'queries',
        'policy_use_candidate_rate',
        'baseline_hit@100',
        'rrf_hit@100',
        'delta_hit@100',
        'gain@100',
        'loss@100',
        'gain_rate@100',
        'loss_rate@100',
    ]
    write_tsv(args.output_dir / 'feature_bucket_summary.tsv', bucket_rows, bucket_columns)

    global_rates: dict[tuple[str, str], float] = {}
    for surface, budget, _root in candidate_roots:
        matching = [
            row
            for row in bucket_rows
            if row['surface'] == surface
            and row['budget'] == budget
            and row['feature'] == 'rrf_top1_support_count'
        ]
        total = sum(int(row['queries']) for row in matching)
        if total:
            global_rates[(surface, budget)] = sum(
                int(row['queries']) * float(row['policy_use_candidate_rate'])
                for row in matching
            ) / total

    signal_rows: list[dict[str, Any]] = []
    min_bucket_queries = int(args.min_bucket_queries)
    for row in bucket_rows:
        if int(row['queries']) < min_bucket_queries:
            continue
        global_rate = global_rates.get((row['surface'], row['budget']), 0.0)
        signal = float(row['policy_use_candidate_rate']) - global_rate
        signal_rows.append(
            {
                **row,
                'global_policy_use_candidate_rate': global_rate,
                'policy_use_candidate_lift': signal,
                'abs_policy_use_candidate_lift': abs(signal),
            },
        )
    signal_rows = sorted(
        signal_rows,
        key=lambda row: (
            -float(row['abs_policy_use_candidate_lift']),
            -int(row['queries']),
            str(row['surface']),
            str(row['budget']),
            str(row['feature']),
            str(row['bucket']),
        ),
    )
    signal_columns = bucket_columns + [
        'global_policy_use_candidate_rate',
        'policy_use_candidate_lift',
        'abs_policy_use_candidate_lift',
    ]
    write_tsv(args.output_dir / 'feature_signal_summary.tsv', signal_rows, signal_columns)

    example_columns = [
        'surface',
        'budget',
        'query_id',
        'family',
        'baseline_rank',
        'rrf_rank',
        'rrf_top1_support_count',
        'rrf_top1_best_profile',
        'rrf_top20_anchor_top100_count',
        'rrf_top100_anchor_top100_count',
        'rrf_top100_unique_expansion_count',
        'rrf_top100_multi_profile_count',
        'rank_overlap_min_pair_top100',
        'policy_use_candidate',
    ]
    write_tsv(
        args.output_dir / 'rrf_loss100_examples.tsv',
        loss_examples[:1000],
        example_columns,
    )
    write_tsv(
        args.output_dir / 'rrf_gain100_examples.tsv',
        gain_examples[:1000],
        example_columns,
    )

    summary = {
        'budgets': sorted({budget for _surface, budget, _root in candidate_roots}),
        'candidate_roots': [
            {'surface': surface, 'budget': budget, 'path': str(root)}
            for surface, budget, root in candidate_roots
        ],
        'feature_bucket_summary_tsv': str(args.output_dir / 'feature_bucket_summary.tsv'),
        'feature_signal_summary_tsv': str(args.output_dir / 'feature_signal_summary.tsv'),
        'features': list(DEFAULT_FEATURES),
        'gain100_examples_tsv': str(args.output_dir / 'rrf_gain100_examples.tsv'),
        'loss100_examples_tsv': str(args.output_dir / 'rrf_loss100_examples.tsv'),
        'min_bucket_queries': min_bucket_queries,
        'paired_query_outcomes': str(args.paired_query_outcomes),
        'policy': str(args.policy),
        'policy_family_decisions': str(args.policy_family_decisions),
        'profiles': profiles,
        'query_feature_rows': str(query_feature_path),
        'query_feature_rows_count': query_count,
        'ranker': str(args.ranker),
        'schema_version': 1,
        'surfaces': surfaces,
    }
    summary_path = args.output_dir / 'score_fusion_feature_audit_summary.json'
    write_json(summary_path, summary)

    md_lines = [
        '# QA M7 Stage2 Score-Fusion Feature Audit',
        '',
        f'policy target = `{args.policy}`',
        f'ranker = `{args.ranker}`',
        f'query feature rows = {query_count}',
        '',
        '## Top Policy-Separating Feature Buckets',
        '',
        '| surface | budget | feature | bucket | queries | use RRF rate | lift | loss@100 rate | delta@100 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in signal_rows[:30]:
        md_lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    str(row['budget']),
                    str(row['feature']),
                    str(row['bucket']),
                    str(row['queries']),
                    f'{float(row["policy_use_candidate_rate"]):.6f}',
                    f'{float(row["policy_use_candidate_lift"]):+.6f}',
                    f'{float(row["loss_rate@100"]):.6f}',
                    f'{float(row["delta_hit@100"]):+.6f}',
                ],
            )
            + ' |',
        )
    (args.output_dir / 'score_fusion_feature_audit_summary.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'summary': str(summary_path),
                'query_feature_rows': query_count,
                'feature_signal_rows': len(signal_rows),
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
