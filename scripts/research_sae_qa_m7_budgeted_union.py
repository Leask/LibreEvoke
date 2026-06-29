#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence


DEFAULT_BUDGETS = (200, 400, 800)
DEFAULT_PREFIX_KS = (20, 50, 100, 200, 400, 800)


@dataclass(frozen=True)
class RankingRow:
    query_id: str
    query_text: str
    relevant: set[str]
    items: list[tuple[str, float]]
    rank_by_doc: dict[str, int]
    score_by_doc: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build and audit budgeted M6E/M7F/M7I candidate-union roots from '
            'full-corpus QA rankings.'
        ),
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
        required=True,
        help='Surface corpus spec: surface:/path/to/root with documents/queries/qrels.',
    )
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--source', default='sae')
    parser.add_argument('--anchor-profile', default='m6e')
    parser.add_argument('--budgets', default=','.join(str(v) for v in DEFAULT_BUDGETS))
    parser.add_argument(
        '--prefix-ks',
        default=','.join(str(v) for v in DEFAULT_PREFIX_KS),
    )
    parser.add_argument(
        '--anchor-keep',
        type=int,
        default=100,
        help='Always retain this many anchor-profile docs before RRF fill.',
    )
    parser.add_argument('--source-pool-k', type=int, default=1000)
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument(
        '--profile-weight',
        action='append',
        default=[],
        help='Optional weight spec profile:float for RRF scoring.',
    )
    parser.add_argument('--split', default='dev')
    parser.add_argument(
        '--row-category',
        default='qa_m7_stage2_budgeted_union',
    )
    parser.add_argument(
        '--write-candidate-metadata',
        action='store_true',
        help=(
            'Write per-candidate profile rank/score metadata. This is large '
            'for B400/B800 and is disabled by default.'
        ),
    )
    return parser.parse_args()


def parse_ints(raw: str, *, name: str) -> list[int]:
    values = [int(part) for part in raw.split(',') if part.strip()]
    if not values:
        raise ValueError(f'no {name} values provided')
    if any(value <= 0 for value in values):
        raise ValueError(f'{name} values must be positive: {values}')
    return sorted(set(values))


def parse_colon_spec(raw: str, expected: int) -> list[str]:
    parts = raw.split(':', expected - 1)
    if len(parts) != expected or any(part == '' for part in parts):
        raise ValueError(f'invalid spec: {raw!r}')
    return parts


def parse_profile_weights(specs: Sequence[str]) -> dict[str, float]:
    output: dict[str, float] = {}
    for raw in specs:
        profile, value = parse_colon_spec(raw, 2)
        output[profile] = float(value)
    return output


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def symlink_or_replace(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def ranking_items(row: dict[str, Any], source: str) -> list[tuple[str, float]]:
    values = row.get(source)
    if values is None:
        raise KeyError(f'row {row.get("query_id")} missing ranking source {source!r}')
    return [(str(item[0]), float(item[1])) for item in values]


def load_rankings(
    specs: Sequence[str],
    *,
    source: str,
) -> tuple[dict[str, dict[str, dict[str, RankingRow]]], list[str], list[str]]:
    data: dict[str, dict[str, dict[str, RankingRow]]] = defaultdict(dict)
    profiles: set[str] = set()
    surfaces: set[str] = set()
    for raw in specs:
        profile, surface, path_text = parse_colon_spec(raw, 3)
        path = Path(path_text)
        if not path.is_file():
            raise FileNotFoundError(path)
        profiles.add(profile)
        surfaces.add(surface)
        rows: dict[str, RankingRow] = {}
        for row in iter_jsonl(path):
            query_id = str(row['query_id'])
            items = ranking_items(row, source)
            rank_by_doc: dict[str, int] = {}
            score_by_doc: dict[str, float] = {}
            for rank, (doc_id, score) in enumerate(items, start=1):
                if doc_id not in rank_by_doc:
                    rank_by_doc[doc_id] = rank
                    score_by_doc[doc_id] = score
            rows[query_id] = RankingRow(
                query_id=query_id,
                query_text=str(row.get('query_text') or ''),
                relevant={str(value) for value in row.get('relevant') or []},
                items=items,
                rank_by_doc=rank_by_doc,
                score_by_doc=score_by_doc,
            )
        data[surface][profile] = rows
    return data, sorted(profiles), sorted(surfaces)


def common_query_ids(rows_by_profile: dict[str, dict[str, RankingRow]]) -> list[str]:
    sets = [set(rows) for rows in rows_by_profile.values()]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def first_positive_rank(doc_ids: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(doc_ids, start=1):
        if doc_id in relevant:
            return index
    return None


def hit_rate(ranks: Sequence[int | None], k: int) -> float:
    return sum(1 for rank in ranks if rank is not None and rank <= k) / max(
        1,
        len(ranks),
    )


def mean_or_zero(values: Sequence[float]) -> float:
    return float(mean(values)) if values else 0.0


def profile_doc_payload(
    doc_id: str,
    rows_by_profile: dict[str, RankingRow],
    profiles: Sequence[str],
) -> tuple[dict[str, int], dict[str, float], list[str], float, float, int]:
    ranks: dict[str, int] = {}
    scores: dict[str, float] = {}
    best_score = 0.0
    best_rank = 1_000_000_000
    for profile in profiles:
        row = rows_by_profile[profile]
        rank = row.rank_by_doc.get(doc_id)
        if rank is None:
            continue
        score = row.score_by_doc.get(doc_id, 0.0)
        ranks[profile] = int(rank)
        scores[profile] = float(score)
        best_score = max(best_score, float(score))
        best_rank = min(best_rank, int(rank))
    hits = sorted(ranks)
    best_rr = 1.0 / best_rank if best_rank < 1_000_000_000 else 0.0
    return ranks, scores, hits, best_score, best_rr, best_rank


def rrf_scores(
    rows_by_profile: dict[str, RankingRow],
    profiles: Sequence[str],
    *,
    source_pool_k: int,
    rrf_k: float,
    profile_weights: dict[str, float],
) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for profile in profiles:
        weight = float(profile_weights.get(profile, 1.0))
        for rank, (doc_id, _score) in enumerate(
            rows_by_profile[profile].items[:source_pool_k],
            start=1,
        ):
            scores[str(doc_id)] += weight / (rrf_k + rank)
    return dict(scores)


def build_budgeted_candidates(
    *,
    rows_by_profile: dict[str, RankingRow],
    profiles: Sequence[str],
    anchor_profile: str,
    budget: int,
    anchor_keep: int,
    source_pool_k: int,
    rrf_k: float,
    profile_weights: dict[str, float],
) -> tuple[list[str], dict[str, float]]:
    if anchor_profile not in rows_by_profile:
        raise ValueError(f'missing anchor profile {anchor_profile!r}')
    rrf = rrf_scores(
        rows_by_profile,
        profiles,
        source_pool_k=source_pool_k,
        rrf_k=rrf_k,
        profile_weights=profile_weights,
    )
    anchor_docs = [
        doc_id
        for doc_id, _score in rows_by_profile[anchor_profile].items[:max(0, anchor_keep)]
    ]
    selected: list[str] = []
    selected_set: set[str] = set()
    for doc_id in anchor_docs:
        if doc_id in selected_set:
            continue
        selected.append(doc_id)
        selected_set.add(doc_id)
        if len(selected) >= budget:
            return selected, rrf

    all_docs = set(rrf)
    for profile in profiles:
        all_docs.update(
            doc_id
            for doc_id, _score in rows_by_profile[profile].items[:source_pool_k]
        )

    def sort_key(doc_id: str) -> tuple[int, int, float, float, str]:
        ranks, _scores, hits, best_score, _best_rr, best_rank = profile_doc_payload(
            doc_id,
            rows_by_profile,
            profiles,
        )
        anchor_rank = ranks.get(anchor_profile, 1_000_000_000)
        return (
            best_rank,
            -len(hits),
            -float(rrf.get(doc_id, 0.0)),
            -best_score,
            doc_id,
        )

    for doc_id in sorted((doc for doc in all_docs if doc not in selected_set), key=sort_key):
        selected.append(doc_id)
        selected_set.add(doc_id)
        if len(selected) >= budget:
            break
    return selected, rrf


def row_for_candidates(
    *,
    surface: str,
    query_id: str,
    candidate_doc_ids: list[str],
    relevant: set[str],
    rows_by_profile: dict[str, RankingRow],
    profiles: Sequence[str],
    rrf: dict[str, float],
    budget: int,
    split: str,
    row_category: str,
) -> dict[str, Any]:
    labels = [1.0 if doc_id in relevant else 0.0 for doc_id in candidate_doc_ids]
    best_scores: list[float] = []
    rrf_values: list[float] = []
    for doc_id in candidate_doc_ids:
        _ranks, _scores, _hits, best_score, _best_rr, _best_rank = profile_doc_payload(
            doc_id,
            rows_by_profile,
            profiles,
        )
        best_scores.append(best_score)
        rrf_values.append(float(rrf.get(doc_id, 0.0)))
    return {
        'bm25_scores': rrf_values,
        'candidate_doc_ids': candidate_doc_ids,
        'dense_scores': best_scores,
        'id': f'qa-m7-stage2-budgeted-union:{surface}:B{budget}:{query_id}',
        'labels': labels,
        'query_id': query_id,
        'row_category': row_category,
        'row_weight': 1.0,
        'source_family': f'qa_m7_stage2_budgeted_union:{surface}:B{budget}',
        'split': split,
    }


def metadata_for_candidates(
    *,
    surface: str,
    query_id: str,
    candidate_doc_ids: list[str],
    relevant: set[str],
    rows_by_profile: dict[str, RankingRow],
    profiles: Sequence[str],
    rrf: dict[str, float],
    budget: int,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for union_rank, doc_id in enumerate(candidate_doc_ids, start=1):
        ranks, scores, hits, best_score, best_rr, best_rank = profile_doc_payload(
            doc_id,
            rows_by_profile,
            profiles,
        )
        candidates.append(
            {
                'doc_id': doc_id,
                'is_relevant': doc_id in relevant,
                'profile_hits': hits,
                'profile_ranks': ranks,
                'profile_scores': scores,
                'union_rank': union_rank,
                'union_rrf_score': float(rrf.get(doc_id, 0.0)),
                'best_profile_score': best_score,
                'best_reciprocal_rank': best_rr,
                'best_rank': None if best_rank >= 1_000_000_000 else best_rank,
            },
        )
    return {
        'budget': budget,
        'candidates': candidates,
        'first_positive_rank': first_positive_rank(candidate_doc_ids, relevant),
        'query_id': query_id,
        'surface': surface,
    }


def write_marker(
    path: Path,
    *,
    surface: str,
    source_root: Path,
    budget: int,
    generated_at: str,
) -> None:
    path.write_text(
        '\n'.join(
            [
                '# QA M7 Stage2 Budgeted Union Candidate Root',
                '',
                f'Surface: {surface}',
                f'Budget: {budget}',
                f'Source root: {source_root}',
                f'Generated at: {generated_at}',
                '',
                'This root is generated from full-corpus M6E/M7F/M7I SAE rankings.',
                'It is eval/precompute output, not a training checkpoint.',
                '',
            ],
        ),
        encoding='utf-8',
    )


def candidate_metrics(
    ranks: Sequence[int | None],
    *,
    prefix_ks: Sequence[int],
    budget: int,
) -> dict[str, Any]:
    finite = [float(rank) for rank in ranks if rank is not None]
    output: dict[str, Any] = {
        'candidate_budget': int(budget),
        'hit_count': sum(1 for rank in ranks if rank is not None),
        'miss_count': sum(1 for rank in ranks if rank is None),
        'queries': len(ranks),
        'first_positive_rank_mean': mean_or_zero(finite),
    }
    for k in prefix_ks:
        if k <= budget:
            output[f'hit@{k}'] = hit_rate(ranks, k)
            output[f'hit_count@{k}'] = sum(
                1 for rank in ranks if rank is not None and rank <= k
            )
        else:
            output[f'hit@{k}'] = None
            output[f'hit_count@{k}'] = None
    return output


def write_tsv(path: Path, rows: list[dict[str, Any]], columns: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(str(row.get(column, '')) for column in columns) + '\n')


def surface_roots(specs: Sequence[str]) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for raw in specs:
        surface, path_text = parse_colon_spec(raw, 2)
        root = Path(path_text)
        for name in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
            if not (root / name).is_file():
                raise FileNotFoundError(root / name)
        output[surface] = root
    return output


def build_for_surface(
    *,
    surface: str,
    rows_by_profile: dict[str, dict[str, RankingRow]],
    profiles: Sequence[str],
    budgets: Sequence[int],
    prefix_ks: Sequence[int],
    anchor_profile: str,
    anchor_keep: int,
    source_pool_k: int,
    rrf_k: float,
    profile_weights: dict[str, float],
    source_root: Path,
    output_root: Path,
    split: str,
    row_category: str,
    generated_at: str,
    write_candidate_metadata: bool,
) -> dict[str, Any]:
    query_ids = common_query_ids(rows_by_profile)
    if not query_ids:
        raise ValueError(f'{surface}: no common query ids')
    profile_summary: dict[str, Any] = {}
    for profile in profiles:
        ranks = [
            first_positive_rank(
                [doc_id for doc_id, _score in rows_by_profile[profile][query_id].items],
                rows_by_profile[profile][query_id].relevant,
            )
            for query_id in query_ids
        ]
        profile_summary[profile] = candidate_metrics(
            ranks,
            prefix_ks=prefix_ks,
            budget=max(prefix_ks),
        )

    budget_summary: dict[str, Any] = {}
    budget_rows: list[dict[str, Any]] = []
    for budget in budgets:
        root = output_root / 'candidate_roots' / surface / f'B{budget}'
        root.mkdir(parents=True, exist_ok=True)
        symlink_or_replace(source_root / 'documents.jsonl', root / 'documents.jsonl')
        symlink_or_replace(source_root / 'queries.jsonl', root / 'queries.jsonl')
        symlink_or_replace(source_root / 'quality_qrels.json', root / 'quality_qrels.json')
        write_marker(
            root / 'BUDGETED_UNION_DO_NOT_DELETE.md',
            surface=surface,
            source_root=source_root,
            budget=budget,
            generated_at=generated_at,
        )

        ranks: list[int | None] = []
        anchor_ranks: list[int | None] = []
        rows_with_positive = 0
        selected_profile_counter = Counter()
        selected_profile_hit_counter = Counter()
        anchor_top_retained = 0
        total_rows = 0
        candidate_path = root / 'candidate_rows.jsonl'
        metadata_path = root / 'candidate_metadata.jsonl'
        metadata_handle = (
            metadata_path.open('w', encoding='utf-8')
            if write_candidate_metadata
            else None
        )
        if metadata_handle is None:
            metadata_path.write_text('', encoding='utf-8')
        try:
            candidate_handle = candidate_path.open('w', encoding='utf-8')
            try:
                for query_id in query_ids:
                    query_rows = {
                        profile: rows_by_profile[profile][query_id]
                        for profile in profiles
                    }
                    selected, rrf = build_budgeted_candidates(
                        rows_by_profile=query_rows,
                        profiles=profiles,
                        anchor_profile=anchor_profile,
                        budget=budget,
                        anchor_keep=min(anchor_keep, budget),
                        source_pool_k=source_pool_k,
                        rrf_k=rrf_k,
                        profile_weights=profile_weights,
                    )
                    relevant = query_rows[anchor_profile].relevant
                    rank = first_positive_rank(selected, relevant)
                    anchor_rank = first_positive_rank(
                        [
                            doc_id
                            for doc_id, _score in query_rows[anchor_profile].items[
                                :budget
                            ]
                        ],
                        relevant,
                    )
                    ranks.append(rank)
                    anchor_ranks.append(anchor_rank)
                    if rank is not None:
                        rows_with_positive += 1
                    anchor_prefix = {
                        doc_id
                        for doc_id, _score in query_rows[anchor_profile].items[
                            : min(anchor_keep, budget)
                        ]
                    }
                    anchor_top_retained += len(anchor_prefix & set(selected))
                    for doc_id in selected:
                        (
                            ranks_by_profile,
                            _scores,
                            hits,
                            _best_score,
                            _best_rr,
                            best_rank,
                        ) = profile_doc_payload(doc_id, query_rows, profiles)
                        if best_rank < 1_000_000_000:
                            best_profiles = [
                                profile
                                for profile, doc_rank in ranks_by_profile.items()
                                if doc_rank == best_rank
                            ]
                            if best_profiles:
                                selected_profile_counter[sorted(best_profiles)[0]] += 1
                        for profile in hits:
                            selected_profile_hit_counter[profile] += 1
                    candidate_handle.write(
                        json.dumps(
                            row_for_candidates(
                                surface=surface,
                                query_id=query_id,
                                candidate_doc_ids=selected,
                                relevant=relevant,
                                rows_by_profile=query_rows,
                                profiles=profiles,
                                rrf=rrf,
                                budget=budget,
                                split=split,
                                row_category=row_category,
                            ),
                            sort_keys=True,
                        )
                        + '\n',
                    )
                    if metadata_handle is not None:
                        metadata_handle.write(
                            json.dumps(
                                metadata_for_candidates(
                                    surface=surface,
                                    query_id=query_id,
                                    candidate_doc_ids=selected,
                                    relevant=relevant,
                                    rows_by_profile=query_rows,
                                    profiles=profiles,
                                    rrf=rrf,
                                    budget=budget,
                                ),
                                sort_keys=True,
                            )
                            + '\n',
                        )
                    total_rows += 1
            finally:
                candidate_handle.close()
        finally:
            if metadata_handle is not None:
                metadata_handle.close()

        metrics = candidate_metrics(ranks, prefix_ks=prefix_ks, budget=budget)
        anchor_metrics = candidate_metrics(
            anchor_ranks,
            prefix_ks=prefix_ks,
            budget=budget,
        )
        for k in prefix_ks:
            if k <= budget:
                metrics[f'anchor_{anchor_profile}_hit@{k}'] = anchor_metrics[f'hit@{k}']
                metrics[f'gain_vs_anchor@{k}'] = (
                    metrics[f'hit@{k}'] - anchor_metrics[f'hit@{k}']
                )
            else:
                metrics[f'anchor_{anchor_profile}_hit@{k}'] = None
                metrics[f'gain_vs_anchor@{k}'] = None
        metrics.update(
            {
                'anchor_keep': min(anchor_keep, budget),
                'anchor_top_retained_mean': anchor_top_retained / max(1, total_rows),
                'candidate_metadata': str(metadata_path),
                'candidate_metadata_written': bool(write_candidate_metadata),
                'candidate_rows': str(candidate_path),
                'candidate_root': str(root),
                'rows_with_positive': rows_with_positive,
                'selected_best_profile_counts': dict(
                    sorted(selected_profile_counter.items()),
                ),
                'selected_profile_presence_counts': dict(
                    sorted(selected_profile_hit_counter.items()),
                ),
            },
        )
        budget_summary[f'B{budget}'] = metrics
        budget_rows.append(
            {
                'surface': surface,
                'budget': budget,
                **{
                    key: value
                    for key, value in metrics.items()
                    if isinstance(value, (int, float)) or value is None
                },
            },
        )
        write_json(
            root / 'm130_candidate_rows_summary.json',
            {
                'budget': budget,
                'candidate_rows': total_rows,
                'generated_at': generated_at,
                'profile_weights': profile_weights,
                'profiles': list(profiles),
                'rows_with_positive': rows_with_positive,
                'source_pool_k': source_pool_k,
                'source_root': str(source_root),
                'surface': surface,
                **metrics,
            },
        )

    return {
        'budgets': budget_summary,
        'profile_summary': profile_summary,
        'query_count': len(query_ids),
        'surface_root': str(source_root),
        'tsv_rows': budget_rows,
    }


def write_markdown_summary(
    path: Path,
    *,
    summary: dict[str, Any],
    budgets: Sequence[int],
    prefix_ks: Sequence[int],
    anchor_profile: str,
) -> None:
    lines = [
        '# QA M7 Stage2 Budgeted Union',
        '',
        f'anchor = `{anchor_profile}`',
        f'budgets = `{",".join(str(v) for v in budgets)}`',
        '',
    ]
    for surface, payload in summary['surfaces'].items():
        lines.extend([f'## {surface}', ''])
        headers = ['budget', 'rows_with_positive']
        headers.extend(f'hit@{k}' for k in prefix_ks)
        headers.extend(f'gain_vs_{anchor_profile}@{k}' for k in prefix_ks)
        lines.append('| ' + ' | '.join(headers) + ' |')
        lines.append('| ' + ' | '.join(['---'] + ['---:' for _ in headers[1:]]) + ' |')
        for budget in budgets:
            metrics = payload['budgets'][f'B{budget}']
            values: list[str] = [f'B{budget}', str(metrics['rows_with_positive'])]
            for k in prefix_ks:
                value = metrics.get(f'hit@{k}')
                values.append('-' if value is None else f'{value:.6f}')
            for k in prefix_ks:
                value = metrics.get(f'gain_vs_anchor@{k}')
                values.append('-' if value is None else f'{value:+.6f}')
            lines.append('| ' + ' | '.join(values) + ' |')
        lines.append('')
        lines.append('| budget | candidate root |')
        lines.append('| --- | --- |')
        for budget in budgets:
            metrics = payload['budgets'][f'B{budget}']
            lines.append(f'| B{budget} | `{metrics["candidate_root"]}` |')
        lines.append('')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    budgets = parse_ints(str(args.budgets), name='budget')
    prefix_ks = parse_ints(str(args.prefix_ks), name='prefix-k')
    generated_at = utc_now()
    args.output_root.mkdir(parents=True, exist_ok=True)

    roots = surface_roots(list(args.surface_root))
    data, profiles, surfaces = load_rankings(list(args.ranking), source=str(args.source))
    if args.anchor_profile not in profiles:
        raise ValueError(f'anchor profile {args.anchor_profile!r} not in {profiles}')
    missing_roots = sorted(set(surfaces) - set(roots))
    if missing_roots:
        raise ValueError(f'missing --surface-root for {missing_roots}')
    profile_weights = parse_profile_weights(list(args.profile_weight))

    surface_payloads: dict[str, Any] = {}
    tsv_rows: list[dict[str, Any]] = []
    for surface in surfaces:
        rows_by_profile = data[surface]
        missing_profiles = sorted(set(profiles) - set(rows_by_profile))
        if missing_profiles:
            raise ValueError(f'{surface} missing profiles {missing_profiles}')
        payload = build_for_surface(
            surface=surface,
            rows_by_profile=rows_by_profile,
            profiles=profiles,
            budgets=budgets,
            prefix_ks=prefix_ks,
            anchor_profile=str(args.anchor_profile),
            anchor_keep=int(args.anchor_keep),
            source_pool_k=int(args.source_pool_k),
            rrf_k=float(args.rrf_k),
            profile_weights=profile_weights,
            source_root=roots[surface],
            output_root=args.output_root,
            split=str(args.split),
            row_category=str(args.row_category),
            generated_at=generated_at,
            write_candidate_metadata=bool(args.write_candidate_metadata),
        )
        tsv_rows.extend(payload.pop('tsv_rows'))
        surface_payloads[surface] = payload

    summary = {
        'schema_version': 1,
        'anchor_keep': int(args.anchor_keep),
        'anchor_profile': str(args.anchor_profile),
        'budgets': budgets,
        'generated_at': generated_at,
        'output_root': str(args.output_root),
        'prefix_ks': prefix_ks,
        'profile_weights': profile_weights,
        'profiles': profiles,
        'row_category': str(args.row_category),
        'rrf_k': float(args.rrf_k),
        'source': str(args.source),
        'source_pool_k': int(args.source_pool_k),
        'surfaces': surface_payloads,
        'write_candidate_metadata': bool(args.write_candidate_metadata),
    }
    summary_path = args.output_root / 'budgeted_union_summary.json'
    write_json(summary_path, summary)
    write_markdown_summary(
        args.output_root / 'budgeted_union_summary.md',
        summary=summary,
        budgets=budgets,
        prefix_ks=prefix_ks,
        anchor_profile=str(args.anchor_profile),
    )
    tsv_columns = [
        'surface',
        'budget',
        'queries',
        'rows_with_positive',
        'miss_count',
        'first_positive_rank_mean',
    ]
    for k in prefix_ks:
        tsv_columns.extend(
            [
                f'hit@{k}',
                f'anchor_{args.anchor_profile}_hit@{k}',
                f'gain_vs_anchor@{k}',
            ],
        )
    write_tsv(args.output_root / 'budgeted_union_summary.tsv', tsv_rows, tsv_columns)
    print(
        json.dumps(
            {
                'candidate_roots': str(args.output_root / 'candidate_roots'),
                'summary': str(summary_path),
                'surfaces': surfaces,
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
