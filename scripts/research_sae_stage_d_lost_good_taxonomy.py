#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build rank/score taxonomy for Stage-D already-good losses.',
    )
    parser.add_argument('--heldout-eval', type=Path, required=True)
    parser.add_argument(
        '--d0-rankings',
        default='',
        help=(
            'Optional D0 rankings JSONL path(s). If omitted or if query ids do not '
            'overlap the heldout manifest, D0 rank falls back to '
            'first_positive_rank_base1000 from --heldout-eval.'
        ),
    )
    parser.add_argument(
        '--run',
        action='append',
        default=[],
        help='Run spec label=rankings_jsonl[,rankings_jsonl...]',
    )
    parser.add_argument('--source', default='sae')
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def load_rankings(raw_paths: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for raw_path in raw_paths.split(','):
        raw_path = raw_path.strip()
        if not raw_path:
            continue
        path = Path(raw_path)
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                output[str(row['query_id'])] = row
    return output


def ranking_pairs(row: dict[str, Any] | None, source: str) -> list[tuple[str, float]]:
    if not row:
        return []
    pairs = []
    for item in row.get(source) or []:
        if len(item) >= 2:
            pairs.append((str(item[0]), float(item[1])))
    return pairs


def first_positive(
    pairs: Sequence[tuple[str, float]],
    relevant: set[str],
) -> tuple[int | None, str | None, float | None]:
    for index, (doc_id, score) in enumerate(pairs, start=1):
        if doc_id in relevant:
            return index, doc_id, score
    return None, None, None


def score_at_rank(pairs: Sequence[tuple[str, float]], rank: int) -> float | None:
    if len(pairs) < rank:
        return None
    return float(pairs[rank - 1][1])


def parse_run_spec(raw: str) -> tuple[str, str]:
    parts = raw.split('=', 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f'invalid run spec: {raw!r}')
    return parts[0], parts[1]


def heldout_already_good(path: Path) -> list[dict[str, Any]]:
    details = load_json(path).get('details') or []
    return [row for row in details if str(row.get('bucket')) == 'already_good']


def mode_for_loss(row: dict[str, Any]) -> str:
    rank = row.get('run_positive_rank')
    score_delta = row.get('positive_score_delta')
    boundary_delta = row.get('rank100_boundary_delta')
    if rank is None or int(rank) > 500:
        return 'D_positive_outside_top500_or_missing'
    if int(rank) <= 150:
        return 'C_boundary_fragile_101_150'
    if score_delta is not None and score_delta < -0.5:
        return 'A_positive_score_down'
    if boundary_delta is not None and boundary_delta > 0.0:
        return 'B_rank100_boundary_up'
    return 'mixed_or_unclassified'


def top_new_negatives(
    *,
    d0_pairs: Sequence[tuple[str, float]],
    run_pairs: Sequence[tuple[str, float]],
    relevant: set[str],
    positive_score: float | None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    d0_top100 = {doc_id for doc_id, _score in d0_pairs[:100]}
    rows = []
    for rank, (doc_id, score) in enumerate(run_pairs, start=1):
        if doc_id in relevant:
            continue
        if positive_score is not None and score <= positive_score:
            break
        if doc_id in d0_top100:
            continue
        rows.append({'doc_id': doc_id, 'rank': rank, 'score': score})
        if len(rows) >= limit:
            break
    return rows


def taxonomy_for_run(
    *,
    label: str,
    already_good: Sequence[dict[str, Any]],
    d0_rankings: dict[str, dict[str, Any]],
    run_rankings: dict[str, dict[str, Any]],
    source: str,
) -> dict[str, Any]:
    rows = []
    losses = []
    for detail in already_good:
        qid = str(detail['qid'])
        d0_row = d0_rankings.get(qid)
        run_row = run_rankings.get(qid)
        relevant = set(str(doc_id) for doc_id in (run_row or d0_row or {}).get('relevant', []))
        if not relevant:
            continue
        d0_pairs = ranking_pairs(d0_row, source)
        run_pairs = ranking_pairs(run_row, source)
        d0_rank, d0_doc, d0_score = first_positive(d0_pairs, relevant)
        d0_rank_source = 'rankings'
        if d0_rank is None:
            base_rank = detail.get('first_positive_rank_base1000')
            d0_rank = int(base_rank) if base_rank is not None else None
            d0_rank_source = 'heldout_manifest'
        run_rank, run_doc, run_score = first_positive(run_pairs, relevant)
        d0_boundary = score_at_rank(d0_pairs, 100)
        run_boundary = score_at_rank(run_pairs, 100)
        lost = (d0_rank is not None and d0_rank <= 100) and (
            run_rank is None or run_rank > 100
        )
        row = {
            'dataset': detail.get('dataset'),
            'd0_positive_doc_id': d0_doc,
            'd0_positive_rank': d0_rank,
            'd0_positive_rank_source': d0_rank_source,
            'd0_positive_score': d0_score,
            'd0_rank100_score': d0_boundary,
            'lost_good': lost,
            'query_id': qid,
            'run_label': label,
            'run_positive_doc_id': run_doc,
            'run_positive_rank': run_rank,
            'run_positive_score': run_score,
            'run_rank100_score': run_boundary,
        }
        row['positive_score_delta'] = (
            None if d0_score is None or run_score is None else run_score - d0_score
        )
        row['rank100_boundary_delta'] = (
            None
            if d0_boundary is None or run_boundary is None
            else run_boundary - d0_boundary
        )
        row['negatives_above_positive_count'] = sum(
            1
            for doc_id, score in run_pairs
            if doc_id not in relevant
            and (run_score is None or score > run_score)
        )
        row['d0_top100_available'] = bool(d0_pairs)
        if d0_pairs:
            d0_top100 = {doc_id for doc_id, _score in d0_pairs[:100]}
            row['new_negatives_above_positive_count'] = sum(
                1
                for doc_id, score in run_pairs
                if doc_id not in relevant
                and doc_id not in d0_top100
                and (run_score is None or score > run_score)
            )
            row['top_new_negatives_above_positive'] = top_new_negatives(
                d0_pairs=d0_pairs,
                run_pairs=run_pairs,
                relevant=relevant,
                positive_score=run_score,
            )
        else:
            row['new_negatives_above_positive_count'] = None
            row['top_new_negatives_above_positive'] = []
        if lost:
            row['failure_mode'] = mode_for_loss(row)
            losses.append(row)
        rows.append(row)

    return {
        'all_already_good_rows': rows,
        'lost_good_rows': losses,
        'summary': {
            'already_good_total': len(rows),
            'failure_mode_counts': dict(Counter(row['failure_mode'] for row in losses)),
            'lost_good_count': len(losses),
            'retained_at_100': len(rows) - len(losses),
        },
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# Stage-D Lost-Good Taxonomy',
        '',
        'Scope: rank/score/boundary taxonomy from existing ranking artifacts. ',
        'Atom overlap, shared contribution retention, and DF-cap crossing are not included in this file.',
        '',
        '| run | lost_good | retained@100 | dominant modes |',
        '| --- | ---: | ---: | --- |',
    ]
    for label, run in payload['runs'].items():
        summary = run['summary']
        modes = ', '.join(
            f'{key}:{value}'
            for key, value in sorted(summary['failure_mode_counts'].items())
        )
        lines.append(
            '| {label} | {lost}/{total} | {retained}/{total} | {modes} |'.format(
                label=label,
                lost=summary['lost_good_count'],
                retained=summary['retained_at_100'],
                total=summary['already_good_total'],
                modes=modes or '',
            ),
        )
    lines.append('')
    lines.append('## Stable Lost Queries')
    lines.append('')
    lines.append('| query_id | lost_in_runs |')
    lines.append('| --- | --- |')
    for qid, labels in payload['stable_lost_queries']:
        lines.append(f"| {qid} | {', '.join(labels)} |")
    lines.append('')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    already_good = heldout_already_good(args.heldout_eval)
    d0_rankings = load_rankings(args.d0_rankings) if args.d0_rankings else {}
    runs = {}
    lost_by_query: dict[str, list[str]] = defaultdict(list)

    for raw in args.run:
        label, rankings = parse_run_spec(raw)
        run = taxonomy_for_run(
            label=label,
            already_good=already_good,
            d0_rankings=d0_rankings,
            run_rankings=load_rankings(rankings),
            source=args.source,
        )
        runs[label] = run
        for row in run['lost_good_rows']:
            lost_by_query[row['query_id']].append(label)

    payload = {
        'coverage_note': {
            'included': [
                'D0 positive rank from D0 rankings when query ids overlap, otherwise first_positive_rank_base1000 from heldout manifest',
                'D0 positive score when D0 rankings cover the heldout query id',
                'run positive rank and score',
                'run rank100 boundary score',
                'D0 rank100 boundary score, positive score delta, rank100 boundary delta, and new negatives above positive only when D0 rankings cover the heldout query id',
                'run negatives above positive count',
                'stable lost-good query ids across runs',
            ],
            'not_included_without_reencoding': [
                'query active atom Jaccard(D0, run)',
                'positive doc active atom Jaccard(D0, run)',
                'shared atoms contribution retained ratio',
                'lost shared atom ids',
                'new high-contribution negative atom ids',
                'lost atoms crossing max_df_ratio cap',
                'atom DF delta',
            ],
        },
        'heldout_eval': str(args.heldout_eval),
        'runs': runs,
        'source': args.source,
        'stable_lost_queries': sorted(
            (
                (qid, labels)
                for qid, labels in lost_by_query.items()
                if len(labels) >= 2
            ),
            key=lambda item: (-len(item[1]), item[0]),
        ),
    }
    write_json(args.output_dir / 'stage_d_lost_good_taxonomy.json', payload)
    write_markdown(args.output_dir / 'stage_d_lost_good_taxonomy.md', payload)
    print(json.dumps(payload['coverage_note'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
