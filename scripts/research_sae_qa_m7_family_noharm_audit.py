#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence


DEFAULT_KS = (20, 50, 100, 200, 400, 800)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Family-level paired no-harm audit for QA M7 Stage2 budgeted RRF '
            'candidate roots against a full-corpus baseline profile.'
        ),
    )
    parser.add_argument('--per-query-profiles', type=Path, required=True)
    parser.add_argument(
        '--candidate-root',
        action='append',
        required=True,
        help='Spec surface:budget:/path/to/candidate_root',
    )
    parser.add_argument(
        '--ranker',
        action='append',
        default=['bm25_scores'],
        help='Score field to audit. Use candidate_order for stored order.',
    )
    parser.add_argument('--baseline-profile', default='m6e')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ks', default=','.join(str(k) for k in DEFAULT_KS))
    parser.add_argument(
        '--min-risk-queries',
        type=int,
        default=20,
        help='Minimum family query count for risk/highlight tables.',
    )
    return parser.parse_args()


def parse_colon_spec(raw: str, expected: int) -> list[str]:
    parts = raw.split(':', expected - 1)
    if len(parts) != expected or any(part == '' for part in parts):
        raise ValueError(f'invalid spec: {raw!r}')
    return parts


def parse_ks(raw: str) -> list[int]:
    values = [int(part) for part in raw.split(',') if part.strip()]
    if not values:
        raise ValueError('no --ks values provided')
    if any(value <= 0 for value in values):
        raise ValueError(f'ks must be positive: {values}')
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


def first_positive_rank(labels: Sequence[float]) -> int | None:
    for index, value in enumerate(labels, start=1):
        if float(value) > 0.0:
            return index
    return None


def score_rank(labels: Sequence[float], scores: Sequence[float]) -> int | None:
    if len(scores) < len(labels):
        raise ValueError(
            f'score length {len(scores)} shorter than labels length {len(labels)}',
        )
    order = sorted(
        range(len(labels)),
        key=lambda index: (-float(scores[index]), index),
    )
    for rank, index in enumerate(order, start=1):
        if float(labels[index]) > 0.0:
            return rank
    return None


def rank_hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def mean_rank(ranks: Sequence[int | None]) -> float:
    finite = [float(rank) for rank in ranks if rank is not None]
    return float(mean(finite)) if finite else 0.0


def load_family_baseline(
    path: Path,
    *,
    baseline_profile: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in iter_jsonl(path):
        surface = str(row['surface'])
        query_id = str(row['query_id'])
        profiles = row.get('profiles') or {}
        profile = profiles.get(baseline_profile)
        if not isinstance(profile, dict):
            raise KeyError(
                f'{path}: query {query_id} missing baseline profile {baseline_profile}',
            )
        output[surface][query_id] = {
            'family': str(row.get('family') or 'unknown'),
            'baseline_rank': profile.get('first_positive_rank'),
        }
    return output


def load_candidate_ranks(
    root: Path,
    *,
    rankers: Sequence[str],
) -> tuple[dict[str, dict[str, int | None]], dict[str, int]]:
    rows: dict[str, dict[str, int | None]] = {}
    lengths: list[int] = []
    for row in iter_jsonl(root / 'candidate_rows.jsonl'):
        query_id = str(row['query_id'])
        labels = [float(value) for value in row.get('labels') or []]
        if not labels:
            raise ValueError(f'{root}: row {row.get("id")} has no labels')
        lengths.append(len(labels))
        payload: dict[str, int | None] = {}
        for ranker in rankers:
            if ranker == 'candidate_order':
                payload[ranker] = first_positive_rank(labels)
                continue
            scores = [float(value) for value in row.get(ranker) or []]
            payload[ranker] = score_rank(labels, scores)
        rows[query_id] = payload
    stats = {
        'rows': len(rows),
        'candidate_length_min': min(lengths) if lengths else 0,
        'candidate_length_max': max(lengths) if lengths else 0,
    }
    return rows, stats


def paired_metrics(
    baseline_ranks: Sequence[int | None],
    candidate_ranks: Sequence[int | None],
    ks: Sequence[int],
) -> dict[str, Any]:
    output: dict[str, Any] = {
        'baseline_first_positive_rank_mean': mean_rank(baseline_ranks),
        'candidate_first_positive_rank_mean': mean_rank(candidate_ranks),
        'queries': len(baseline_ranks),
    }
    for k in ks:
        baseline_hit = [rank_hit(rank, k) for rank in baseline_ranks]
        candidate_hit = [rank_hit(rank, k) for rank in candidate_ranks]
        gain = sum(1 for b, c in zip(baseline_hit, candidate_hit) if c and not b)
        loss = sum(1 for b, c in zip(baseline_hit, candidate_hit) if b and not c)
        both_hit = sum(1 for b, c in zip(baseline_hit, candidate_hit) if b and c)
        both_miss = sum(1 for b, c in zip(baseline_hit, candidate_hit) if not b and not c)
        base_count = sum(1 for value in baseline_hit if value)
        cand_count = sum(1 for value in candidate_hit if value)
        queries = max(1, len(baseline_hit))
        output[f'baseline_hit@{k}'] = base_count / queries
        output[f'candidate_hit@{k}'] = cand_count / queries
        output[f'delta_hit@{k}'] = (cand_count - base_count) / queries
        output[f'baseline_hit_count@{k}'] = base_count
        output[f'candidate_hit_count@{k}'] = cand_count
        output[f'gain@{k}'] = gain
        output[f'loss@{k}'] = loss
        output[f'net@{k}'] = gain - loss
        output[f'both_hit@{k}'] = both_hit
        output[f'both_miss@{k}'] = both_miss
    return output


def compact_row(
    *,
    surface: str,
    budget: str,
    ranker: str,
    family: str,
    baseline_ranks: Sequence[int | None],
    candidate_ranks: Sequence[int | None],
    ks: Sequence[int],
) -> dict[str, Any]:
    row = {
        'surface': surface,
        'budget': budget,
        'ranker': ranker,
        'family': family,
        **paired_metrics(baseline_ranks, candidate_ranks, ks),
    }
    return row


def main() -> int:
    args = parse_args()
    ks = parse_ks(str(args.ks))
    rankers = list(dict.fromkeys(str(value) for value in args.ranker))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    family_baseline = load_family_baseline(
        args.per_query_profiles,
        baseline_profile=str(args.baseline_profile),
    )

    family_rows: list[dict[str, Any]] = []
    surface_rows: list[dict[str, Any]] = []
    per_query_path = args.output_dir / 'paired_query_outcomes.jsonl'
    root_summaries: dict[str, Any] = {}
    with per_query_path.open('w', encoding='utf-8') as query_handle:
        for raw in args.candidate_root:
            surface, budget, path_text = parse_colon_spec(raw, 3)
            root = Path(path_text)
            candidate_rank_by_query, stats = load_candidate_ranks(root, rankers=rankers)
            baseline_by_query = family_baseline.get(surface)
            if baseline_by_query is None:
                raise KeyError(f'missing baseline surface {surface}')
            missing = sorted(set(baseline_by_query) - set(candidate_rank_by_query))
            if missing:
                raise ValueError(
                    f'{surface}/{budget}: candidate root missing {len(missing)} queries; '
                    f'sample={missing[:5]}',
                )
            root_summaries[f'{surface}:{budget}'] = {
                'candidate_root': str(root),
                **stats,
            }
            for ranker in rankers:
                by_family: dict[str, list[tuple[int | None, int | None, str]]] = (
                    defaultdict(list)
                )
                baseline_all: list[int | None] = []
                candidate_all: list[int | None] = []
                for query_id, baseline_payload in baseline_by_query.items():
                    family = str(baseline_payload['family'])
                    baseline_rank = baseline_payload['baseline_rank']
                    candidate_rank = candidate_rank_by_query[query_id][ranker]
                    by_family[family].append((baseline_rank, candidate_rank, query_id))
                    baseline_all.append(baseline_rank)
                    candidate_all.append(candidate_rank)
                    query_payload = {
                        'baseline_profile': str(args.baseline_profile),
                        'baseline_rank': baseline_rank,
                        'budget': budget,
                        'candidate_rank': candidate_rank,
                        'family': family,
                        'query_id': query_id,
                        'ranker': ranker,
                        'surface': surface,
                    }
                    for k in ks:
                        base_hit = rank_hit(baseline_rank, k)
                        cand_hit = rank_hit(candidate_rank, k)
                        query_payload[f'baseline_hit@{k}'] = base_hit
                        query_payload[f'candidate_hit@{k}'] = cand_hit
                        query_payload[f'outcome@{k}'] = (
                            'gain'
                            if cand_hit and not base_hit
                            else 'loss'
                            if base_hit and not cand_hit
                            else 'both_hit'
                            if base_hit and cand_hit
                            else 'both_miss'
                        )
                    query_handle.write(json.dumps(query_payload, sort_keys=True) + '\n')
                surface_rows.append(
                    compact_row(
                        surface=surface,
                        budget=budget,
                        ranker=ranker,
                        family='__all__',
                        baseline_ranks=baseline_all,
                        candidate_ranks=candidate_all,
                        ks=ks,
                    ),
                )
                for family, values in sorted(by_family.items()):
                    family_baseline_ranks = [item[0] for item in values]
                    family_candidate_ranks = [item[1] for item in values]
                    family_rows.append(
                        compact_row(
                            surface=surface,
                            budget=budget,
                            ranker=ranker,
                            family=family,
                            baseline_ranks=family_baseline_ranks,
                            candidate_ranks=family_candidate_ranks,
                            ks=ks,
                        ),
                    )

    base_columns = [
        'surface',
        'budget',
        'ranker',
        'family',
        'queries',
        'baseline_first_positive_rank_mean',
        'candidate_first_positive_rank_mean',
    ]
    metric_columns: list[str] = []
    for k in ks:
        metric_columns.extend(
            [
                f'baseline_hit@{k}',
                f'candidate_hit@{k}',
                f'delta_hit@{k}',
                f'gain@{k}',
                f'loss@{k}',
                f'net@{k}',
            ],
        )
    columns = base_columns + metric_columns
    write_tsv(args.output_dir / 'family_noharm_summary.tsv', family_rows, columns)
    write_tsv(args.output_dir / 'surface_noharm_summary.tsv', surface_rows, columns)

    min_queries = int(args.min_risk_queries)
    risk_rows = [
        row
        for row in family_rows
        if int(row['queries']) >= min_queries
        and (
            float(row.get('delta_hit@20', 0.0)) < 0.0
            or float(row.get('delta_hit@50', 0.0)) < 0.0
            or float(row.get('delta_hit@100', 0.0)) < 0.0
        )
    ]
    risk_rows = sorted(
        risk_rows,
        key=lambda row: (
            float(row.get('delta_hit@100', 0.0)),
            float(row.get('delta_hit@50', 0.0)),
            float(row.get('delta_hit@20', 0.0)),
            -int(row['queries']),
            str(row['family']),
        ),
    )
    gain_rows = [
        row
        for row in family_rows
        if int(row['queries']) >= min_queries
        and (
            float(row.get('delta_hit@100', 0.0)) > 0.0
            or float(row.get('delta_hit@400', 0.0)) > 0.0
            or float(row.get('delta_hit@800', 0.0)) > 0.0
        )
    ]
    gain_rows = sorted(
        gain_rows,
        key=lambda row: (
            -float(row.get('delta_hit@100', 0.0)),
            -float(row.get('delta_hit@400', 0.0)),
            -float(row.get('delta_hit@800', 0.0)),
            -int(row['queries']),
            str(row['family']),
        ),
    )
    highlight_columns = [
        'surface',
        'budget',
        'ranker',
        'family',
        'queries',
        'baseline_hit@20',
        'candidate_hit@20',
        'delta_hit@20',
        'gain@20',
        'loss@20',
        'baseline_hit@50',
        'candidate_hit@50',
        'delta_hit@50',
        'gain@50',
        'loss@50',
        'baseline_hit@100',
        'candidate_hit@100',
        'delta_hit@100',
        'gain@100',
        'loss@100',
        'baseline_hit@400',
        'candidate_hit@400',
        'delta_hit@400',
        'baseline_hit@800',
        'candidate_hit@800',
        'delta_hit@800',
    ]
    write_tsv(
        args.output_dir / 'family_noharm_risks.tsv',
        risk_rows,
        highlight_columns,
    )
    write_tsv(
        args.output_dir / 'family_quality_gains.tsv',
        gain_rows,
        highlight_columns,
    )

    summary = {
        'baseline_profile': str(args.baseline_profile),
        'candidate_roots': root_summaries,
        'family_noharm_summary_tsv': str(args.output_dir / 'family_noharm_summary.tsv'),
        'family_quality_gains_tsv': str(args.output_dir / 'family_quality_gains.tsv'),
        'family_risk_rows': len(risk_rows),
        'family_risks_tsv': str(args.output_dir / 'family_noharm_risks.tsv'),
        'ks': ks,
        'min_risk_queries': min_queries,
        'paired_query_outcomes': str(per_query_path),
        'rankers': rankers,
        'schema_version': 1,
        'surface_noharm_summary': surface_rows,
        'surface_noharm_summary_tsv': str(args.output_dir / 'surface_noharm_summary.tsv'),
    }
    summary_path = args.output_dir / 'family_noharm_audit_summary.json'
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )

    md_lines = [
        '# QA M7 Stage2 Family No-Harm Audit',
        '',
        f'baseline = `{args.baseline_profile}`',
        f'rankers = `{", ".join(rankers)}`',
        '',
        '## Surface Summary',
        '',
    ]
    headers = ['surface', 'budget', 'ranker'] + [f'delta@{k}' for k in ks]
    md_lines.append('| ' + ' | '.join(headers) + ' |')
    md_lines.append('| --- | --- | --- | ' + ' | '.join('---:' for _ in ks) + ' |')
    for row in surface_rows:
        values = [row['surface'], row['budget'], row['ranker']]
        values.extend(f'{float(row[f"delta_hit@{k}"]):+.6f}' for k in ks)
        md_lines.append('| ' + ' | '.join(values) + ' |')
    md_lines.extend(['', '## Top No-Harm Risks', ''])
    md_lines.append('| surface | budget | ranker | family | queries | delta@20 | delta@50 | delta@100 | loss@100 |')
    md_lines.append('| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |')
    for row in risk_rows[:20]:
        md_lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    str(row['budget']),
                    str(row['ranker']),
                    str(row['family']),
                    str(row['queries']),
                    f'{float(row["delta_hit@20"]):+.6f}',
                    f'{float(row["delta_hit@50"]):+.6f}',
                    f'{float(row["delta_hit@100"]):+.6f}',
                    str(row['loss@100']),
                ],
            )
            + ' |',
        )
    md_lines.extend(['', '## Top Quality Gains', ''])
    md_lines.append('| surface | budget | ranker | family | queries | delta@20 | delta@50 | delta@100 | delta@400 | delta@800 |')
    md_lines.append('| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for row in gain_rows[:20]:
        md_lines.append(
            '| '
            + ' | '.join(
                [
                    str(row['surface']),
                    str(row['budget']),
                    str(row['ranker']),
                    str(row['family']),
                    str(row['queries']),
                    f'{float(row["delta_hit@20"]):+.6f}',
                    f'{float(row["delta_hit@50"]):+.6f}',
                    f'{float(row["delta_hit@100"]):+.6f}',
                    f'{float(row["delta_hit@400"]):+.6f}',
                    f'{float(row["delta_hit@800"]):+.6f}',
                ],
            )
            + ' |',
        )
    (args.output_dir / 'family_noharm_audit_summary.md').write_text(
        '\n'.join(md_lines) + '\n',
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'summary': str(summary_path),
                'family_risk_rows': len(risk_rows),
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
