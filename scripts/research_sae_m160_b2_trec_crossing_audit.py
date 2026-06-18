#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


BASELINE_SOURCE = 'bm25_sparse_dot_score_fusion'
POLICY_SOURCE = 'bm25_latent_bm25_raw_head_prune_0p01_score_fusion'
SUPPORT_SOURCES = [
    'baseline_bm25',
    'sparse_dot',
    'latent_bm25_raw_head_prune_0p01',
    BASELINE_SOURCE,
    POLICY_SOURCE,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit trec-covid already-good crossings for fixed-b2 latent BM25.',
    )
    parser.add_argument(
        '--rankings',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/bm25-latent-plan-experiments-v1/'
            'stage13_lt/b2_recall020_broad_step12000/trec-covid/'
            'm160_latent_bm25_rankings.jsonl',
        ),
    )
    parser.add_argument(
        '--qrels',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1/'
            'all-test/trec-covid/quality_qrels.json',
        ),
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/_macro_reports/'
            'fixed_b2_trec_crossing_audit_20260617',
        ),
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ids(row: dict[str, Any], source: str) -> list[str]:
    return [str(doc_id) for doc_id, _score in row[source]]


def score_map(row: dict[str, Any], source: str) -> dict[str, float]:
    if source not in row:
        return {}
    return {str(doc_id): float(score) for doc_id, score in row[source]}


def rank_map(doc_ids: list[str]) -> dict[str, int]:
    return {doc_id: rank for rank, doc_id in enumerate(doc_ids, start=1)}


def dedup(doc_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for doc_id in doc_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        out.append(doc_id)
    return out


def pad_from_baseline(result: list[str], baseline: list[str], *, top_k: int = 100) -> list[str]:
    out = dedup(result)
    for doc_id in baseline:
        if len(out) >= top_k:
            break
        if doc_id not in out:
            out.append(doc_id)
    return out[:top_k]


def apply_band_membership(
    *,
    baseline: list[str],
    candidate: list[str],
    protected_docs: set[str],
    top_k: int = 100,
) -> list[str]:
    result = pad_from_baseline(candidate, baseline, top_k=top_k)
    for cutoff in (10, 20, 100):
        protected = [doc_id for doc_id in baseline[:cutoff] if doc_id in protected_docs]
        protected_set = set(protected)
        missing = [doc_id for doc_id in protected if doc_id not in set(result[:cutoff])]
        if not missing:
            continue
        result = [doc_id for doc_id in result if doc_id not in set(missing)]
        segment = result[:cutoff]
        suffix = result[cutoff:]
        removable_positions = [
            index
            for index, doc_id in enumerate(segment)
            if doc_id not in protected_set
        ]
        displaced: list[str] = []
        for index in reversed(removable_positions[-len(missing):]):
            displaced.append(segment.pop(index))
        displaced.reverse()
        segment.extend(missing)
        result = pad_from_baseline(segment + displaced + suffix, baseline, top_k=top_k)
    return result


def first_positive_rank(doc_ids: list[str], positives: set[str]) -> int | None:
    for rank, doc_id in enumerate(doc_ids, start=1):
        if doc_id in positives:
            return rank
    return None


def apply_first_positive_lock(
    *,
    baseline: list[str],
    candidate: list[str],
    positives: set[str],
    top_k: int = 100,
) -> list[str]:
    first_rank = first_positive_rank(baseline, positives)
    first_doc = baseline[first_rank - 1] if first_rank is not None else None
    if first_doc is None or first_rank is None or first_rank > top_k:
        return pad_from_baseline(candidate, baseline, top_k=top_k)
    locked_docs = {first_doc}
    fill = [doc_id for doc_id in candidate if doc_id not in locked_docs]
    fill.extend(doc_id for doc_id in baseline if doc_id not in locked_docs)
    fill = dedup(fill)
    result: list[str] = []
    fill_index = 0
    for index in range(top_k):
        if index == first_rank - 1:
            result.append(first_doc)
            continue
        while fill_index < len(fill) and fill[fill_index] in result:
            fill_index += 1
        if fill_index < len(fill):
            result.append(fill[fill_index])
            fill_index += 1
    return pad_from_baseline(result, baseline, top_k=top_k)


def oracle_qrel_band_plus_firstpos(
    *,
    baseline: list[str],
    candidate: list[str],
    positives: set[str],
) -> list[str]:
    banded = apply_band_membership(
        baseline=baseline,
        candidate=candidate,
        protected_docs=positives,
    )
    return apply_first_positive_lock(
        baseline=baseline,
        candidate=banded,
        positives=positives,
    )


def qrel_grade(qrels: dict[str, dict[str, float]], query_id: str, doc_id: str) -> float | None:
    grade = qrels.get(query_id, {}).get(doc_id)
    if grade is None:
        return None
    return float(grade)


def grade_status(grade: float | None) -> str:
    if grade is None:
        return 'unjudged'
    if grade <= 0.0:
        return 'judged_zero'
    if grade >= 2.0:
        return 'qrel_grade2'
    return 'qrel_grade1'


def replacement_relation(*, lost_grade: float, replacement_grade: float | None) -> str:
    if replacement_grade is None:
        return 'unjudged'
    if replacement_grade <= 0.0:
        return 'judged_zero'
    if replacement_grade > lost_grade:
        return 'higher_grade_positive'
    if replacement_grade == lost_grade:
        return 'equal_grade_positive'
    return 'lower_grade_positive'


def crossing_type(
    *,
    old_is_first_positive: bool,
    relation: str,
) -> str:
    if old_is_first_positive:
        return 'first_positive_demoted'
    if relation == 'higher_grade_positive':
        return 'higher_grade_qrel_replacement'
    if relation == 'equal_grade_positive':
        return 'equal_grade_qrel_replacement'
    if relation == 'lower_grade_positive':
        return 'lower_grade_qrel_replacement'
    if relation == 'judged_zero':
        return 'qrel_replaced_by_judged_zero'
    return 'qrel_replaced_by_unjudged'


def doc_profile(
    row: dict[str, Any],
    *,
    doc_id: str,
    query_id: str,
    qrels: dict[str, dict[str, float]],
    baseline_ranks: dict[str, int],
    policy_ranks: dict[str, int],
    score_maps: dict[str, dict[str, float]],
) -> dict[str, Any]:
    grade = qrel_grade(qrels, query_id, doc_id)
    return {
        'doc_id': doc_id,
        'qrel_grade': grade,
        'qrel_status': grade_status(grade),
        'baseline_rank': baseline_ranks.get(doc_id),
        'policy_rank': policy_ranks.get(doc_id),
        'scores': {
            source: score_maps[source].get(doc_id)
            for source in SUPPORT_SOURCES
        },
    }


def crossing_surface(
    rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    surface: list[dict[str, Any]] = []
    for row in rows:
        query_id = str(row['query_id'])
        baseline = ids(row, BASELINE_SOURCE)[:100]
        policy = ids(row, POLICY_SOURCE)[:100]
        positives = {
            doc_id
            for doc_id, grade in qrels.get(query_id, {}).items()
            if float(grade) > 0.0
        }
        oracle = oracle_qrel_band_plus_firstpos(
            baseline=baseline,
            candidate=policy,
            positives=positives,
        )
        baseline_ranks = rank_map(baseline)
        policy_ranks = rank_map(policy)
        oracle_ranks = rank_map(oracle)
        score_maps = {source: score_map(row, source) for source in SUPPORT_SOURCES}
        base_first_rank = first_positive_rank(baseline, positives)
        base_first_doc = baseline[base_first_rank - 1] if base_first_rank else None

        for cutoff in (10, 20, 100):
            baseline_top = baseline[:cutoff]
            policy_top = policy[:cutoff]
            policy_top_set = set(policy_top)
            crossing_docs = [
                doc_id
                for doc_id in policy_top
                if baseline_ranks.get(doc_id, cutoff + 1) > cutoff
            ]
            for old_doc_id in baseline_top:
                old_grade = qrel_grade(qrels, query_id, old_doc_id)
                if old_grade is None or old_grade <= 0.0:
                    continue
                if old_doc_id in policy_top_set:
                    continue
                old_is_first = old_doc_id == base_first_doc
                for new_doc_id in crossing_docs:
                    new_grade = qrel_grade(qrels, query_id, new_doc_id)
                    relation = replacement_relation(
                        lost_grade=old_grade,
                        replacement_grade=new_grade,
                    )
                    row_payload: dict[str, Any] = {
                        'query_id': query_id,
                        'domain': 'trec-covid',
                        'cutoff_affected': cutoff,
                        'old_doc_id': old_doc_id,
                        'new_doc_id': new_doc_id,
                        'old_baseline_rank': baseline_ranks.get(old_doc_id),
                        'old_raw_rank': policy_ranks.get(old_doc_id),
                        'old_oracle_rank': oracle_ranks.get(old_doc_id),
                        'new_baseline_rank': baseline_ranks.get(new_doc_id),
                        'new_raw_rank': policy_ranks.get(new_doc_id),
                        'new_oracle_rank': oracle_ranks.get(new_doc_id),
                        'old_qrel_grade': old_grade,
                        'new_qrel_grade': new_grade,
                        'old_qrel_status': grade_status(old_grade),
                        'new_qrel_status': grade_status(new_grade),
                        'old_is_first_positive': old_is_first,
                        'new_is_qrel_positive': (
                            new_grade is not None and new_grade > 0.0
                        ),
                        'crossing_relation': relation,
                        'crossing_type': crossing_type(
                            old_is_first_positive=old_is_first,
                            relation=relation,
                        ),
                        'oracle_restores_old_at_cutoff': (
                            oracle_ranks.get(old_doc_id) is not None
                            and oracle_ranks[old_doc_id] <= cutoff
                        ),
                        'oracle_keeps_new_at_cutoff': (
                            oracle_ranks.get(new_doc_id) is not None
                            and oracle_ranks[new_doc_id] <= cutoff
                        ),
                        'score_features': {
                            source: {
                                'old': score_maps[source].get(old_doc_id),
                                'new': score_maps[source].get(new_doc_id),
                                'delta_new_minus_old': (
                                    score_maps[source][new_doc_id]
                                    - score_maps[source][old_doc_id]
                                    if old_doc_id in score_maps[source]
                                    and new_doc_id in score_maps[source]
                                    else None
                                ),
                            }
                            for source in SUPPORT_SOURCES
                        },
                        'atom_features': {
                            'status': 'deferred',
                            'reason': 'requires latent contribution decomposition pass',
                        },
                    }
                    surface.append(row_payload)
    return surface


def audit(rows: list[dict[str, Any]], qrels: dict[str, dict[str, float]]) -> dict[str, Any]:
    lost_events: list[dict[str, Any]] = []
    first_positive_failures: list[dict[str, Any]] = []
    crossing_status_by_cutoff: dict[str, Counter[str]] = {
        '@10': Counter(),
        '@20': Counter(),
        '@100': Counter(),
    }
    lost_grade_by_cutoff: dict[str, Counter[str]] = {
        '@10': Counter(),
        '@20': Counter(),
        '@100': Counter(),
    }
    event_relation_by_cutoff: dict[str, Counter[str]] = {
        '@10': Counter(),
        '@20': Counter(),
        '@100': Counter(),
    }
    query_lost_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for row in rows:
        query_id = str(row['query_id'])
        baseline = ids(row, BASELINE_SOURCE)
        policy = ids(row, POLICY_SOURCE)
        baseline_ranks = rank_map(baseline)
        policy_ranks = rank_map(policy)
        score_maps = {source: score_map(row, source) for source in SUPPORT_SOURCES}
        positive_docs = {
            doc_id
            for doc_id, grade in qrels.get(query_id, {}).items()
            if float(grade) > 0.0
        }

        base_first = next((doc_id for doc_id in baseline if doc_id in positive_docs), None)
        pol_first = next((doc_id for doc_id in policy if doc_id in positive_docs), None)
        if base_first is not None:
            base_rank = baseline_ranks.get(base_first)
            policy_first_rank = policy_ranks.get(pol_first) if pol_first else None
            if (
                base_rank is not None
                and base_rank <= 100
                and (
                    policy_first_rank is None
                    or policy_first_rank > base_rank
                )
            ):
                first_positive_failures.append(
                    {
                        'query_id': query_id,
                        'baseline_first_positive': doc_profile(
                            row,
                            doc_id=base_first,
                            query_id=query_id,
                            qrels=qrels,
                            baseline_ranks=baseline_ranks,
                            policy_ranks=policy_ranks,
                            score_maps=score_maps,
                        ),
                        'policy_first_positive': (
                            doc_profile(
                                row,
                                doc_id=pol_first,
                                query_id=query_id,
                                qrels=qrels,
                                baseline_ranks=baseline_ranks,
                                policy_ranks=policy_ranks,
                                score_maps=score_maps,
                            )
                            if pol_first is not None
                            else None
                        ),
                    },
                )

        for cutoff in (10, 20, 100):
            cutoff_key = f'@{cutoff}'
            baseline_top = baseline[:cutoff]
            policy_top = policy[:cutoff]
            policy_top_set = set(policy_top)
            crossing_docs = [
                doc_id
                for doc_id in policy_top
                if baseline_ranks.get(doc_id, cutoff + 1) > cutoff
            ]
            crossing_profiles = [
                doc_profile(
                    row,
                    doc_id=doc_id,
                    query_id=query_id,
                    qrels=qrels,
                    baseline_ranks=baseline_ranks,
                    policy_ranks=policy_ranks,
                    score_maps=score_maps,
                )
                for doc_id in crossing_docs
            ]
            for profile in crossing_profiles:
                crossing_status_by_cutoff[cutoff_key][str(profile['qrel_status'])] += 1

            for doc_id in baseline_top:
                lost_grade = qrel_grade(qrels, query_id, doc_id)
                if lost_grade is None or lost_grade <= 0.0:
                    continue
                if doc_id in policy_top_set:
                    continue
                lost_grade_by_cutoff[cutoff_key][grade_status(lost_grade)] += 1
                query_lost_counts[query_id][cutoff_key] += 1
                relations = Counter(
                    replacement_relation(
                        lost_grade=lost_grade,
                        replacement_grade=profile['qrel_grade'],
                    )
                    for profile in crossing_profiles
                )
                if relations.get('higher_grade_positive'):
                    event_type = 'has_higher_grade_replacement'
                elif relations.get('equal_grade_positive'):
                    event_type = 'has_equal_grade_replacement'
                elif relations.get('lower_grade_positive'):
                    event_type = 'has_lower_grade_replacement'
                elif relations.get('judged_zero'):
                    event_type = 'only_judged_zero_or_unjudged'
                else:
                    event_type = 'only_unjudged'
                event_relation_by_cutoff[cutoff_key][event_type] += 1
                if len(lost_events) < 500:
                    lost_events.append(
                        {
                            'query_id': query_id,
                            'cutoff': cutoff,
                            'lost_positive': doc_profile(
                                row,
                                doc_id=doc_id,
                                query_id=query_id,
                                qrels=qrels,
                                baseline_ranks=baseline_ranks,
                                policy_ranks=policy_ranks,
                                score_maps=score_maps,
                            ),
                            'event_type': event_type,
                            'crossing_relation_counts': dict(relations),
                            'crossing_docs': crossing_profiles[:20],
                        },
                    )

    rank_drifts = [
        event['lost_positive']['policy_rank'] - event['lost_positive']['baseline_rank']
        for event in lost_events
        if event['lost_positive']['policy_rank'] is not None
        and event['lost_positive']['baseline_rank'] is not None
    ]
    return {
        'lost_event_count_sampled': len(lost_events),
        'lost_grade_by_cutoff': {
            key: dict(counter)
            for key, counter in lost_grade_by_cutoff.items()
        },
        'crossing_status_by_cutoff': {
            key: dict(counter)
            for key, counter in crossing_status_by_cutoff.items()
        },
        'event_relation_by_cutoff': {
            key: dict(counter)
            for key, counter in event_relation_by_cutoff.items()
        },
        'query_lost_counts': {
            query_id: dict(counter)
            for query_id, counter in sorted(
                query_lost_counts.items(),
                key=lambda item: (
                    -item[1].get('@10', 0),
                    -item[1].get('@20', 0),
                    -item[1].get('@100', 0),
                    item[0],
                ),
            )
        },
        'rank_drift': {
            'count': len(rank_drifts),
            'mean': statistics.fmean(rank_drifts) if rank_drifts else None,
            'median': statistics.median(rank_drifts) if rank_drifts else None,
            'max': max(rank_drifts) if rank_drifts else None,
        },
        'first_positive_failures': first_positive_failures,
        'lost_events': lost_events,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    audit_payload = payload['audit']
    lines = [
        '# Fixed-B2 TREC-COVID Crossing Audit',
        '',
        'Ranking-level audit for `bm25_latent_bm25_raw_head_prune_0p01_score_fusion` vs `bm25_sparse_dot_score_fusion`.',
        'Atom-level contribution decomposition is not included in this pass.',
        '',
        '## Lost Positives',
        '',
        '| Cutoff | Lost grade counts | Event relation counts | Crossing doc statuses |',
        '| --- | --- | --- | --- |',
    ]
    for cutoff in ('@10', '@20', '@100'):
        lines.append(
            '| '
            + cutoff
            + ' | `'
            + json.dumps(audit_payload['lost_grade_by_cutoff'][cutoff], sort_keys=True)
            + '` | `'
            + json.dumps(audit_payload['event_relation_by_cutoff'][cutoff], sort_keys=True)
            + '` | `'
            + json.dumps(audit_payload['crossing_status_by_cutoff'][cutoff], sort_keys=True)
            + '` |',
        )
    lines.extend(
        [
            '',
            '## Rank Drift',
            '',
            f"- `count`: `{audit_payload['rank_drift']['count']}`",
            f"- `mean`: `{audit_payload['rank_drift']['mean']}`",
            f"- `median`: `{audit_payload['rank_drift']['median']}`",
            f"- `max`: `{audit_payload['rank_drift']['max']}`",
            '',
            '## Worst Queries By Lost Count',
            '',
        ],
    )
    for query_id, counts in list(audit_payload['query_lost_counts'].items())[:15]:
        lines.append(f"- `{query_id}`: `{json.dumps(counts, sort_keys=True)}`")
    lines.extend(['', '## First Positive Failures', ''])
    for row in audit_payload['first_positive_failures'][:15]:
        lines.append(f"- `{json.dumps(row, sort_keys=True)}`")
    lines.extend(['', '## Lost Event Examples', ''])
    for row in audit_payload['lost_events'][:20]:
        compact = {
            'query_id': row['query_id'],
            'cutoff': row['cutoff'],
            'event_type': row['event_type'],
            'lost_positive': row['lost_positive'],
            'crossing_relation_counts': row['crossing_relation_counts'],
            'crossing_docs': row['crossing_docs'][:5],
        }
        lines.append(f"- `{json.dumps(compact, sort_keys=True)}`")
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.rankings)
    qrels = json.loads(args.qrels.read_text(encoding='utf-8'))
    surface_rows = crossing_surface(rows, qrels)
    payload = {
        'version': 1,
        'status': 'ready',
        'config': {
            'rankings': str(args.rankings),
            'qrels': str(args.qrels),
            'baseline_source': BASELINE_SOURCE,
            'policy_source': POLICY_SOURCE,
            'support_sources': SUPPORT_SOURCES,
            'limitations': [
                'ranking-level crossing audit only',
                'CN-T0 and pseudo labels are not present in this local triad surface',
                'atom-level contribution decomposition is deferred',
            ],
        },
        'audit': audit(rows, qrels),
        'crossing_surface': {
            'row_count': len(surface_rows),
            'path': str(args.output_dir / 'fixed_b2_trec_crossing_surface.jsonl'),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / 'fixed_b2_trec_crossing_audit.json'
    md_path = args.output_dir / 'fixed_b2_trec_crossing_audit.md'
    surface_path = args.output_dir / 'fixed_b2_trec_crossing_surface.jsonl'
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    md_path.write_text(render_markdown(payload), encoding='utf-8')
    with surface_path.open('w', encoding='utf-8') as handle:
        for row in surface_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    print(json_path)
    print(md_path)
    print(surface_path)


if __name__ == '__main__':
    main()
