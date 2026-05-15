#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render a text-atom deployment quality/cost report.',
    )
    parser.add_argument('--eval-matrix', type=Path, required=True)
    parser.add_argument(
        '--physical',
        action='append',
        default=[],
        metavar='LABEL=PATH',
        help='Physical benchmark JSON labeled by active run.',
    )
    parser.add_argument(
        '--active-sweep',
        type=Path,
        default=None,
        help='Optional eval matrix for query/doc active-budget sweep.',
    )
    parser.add_argument('--output', type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def parse_physical_arg(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise ValueError(f'expected LABEL=PATH for --physical: {value}')
    label, path = value.split('=', 1)
    return label, Path(path)


def best_metric(result: dict[str, Any], metric: str) -> tuple[str, float]:
    best = result['best_student'][metric]
    return str(best[0]), float(best[1])


def render_quality_rows(payload: dict[str, Any]) -> list[str]:
    lines = [
        '## Full15 Quality',
        '',
        '| Active run | Best Recall@100 | Best MRR@20 | '
        'Best NDCG@10 | Best MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for run_name, result in payload['runs'].items():
        _recall_source, recall = best_metric(result, 'recall@100')
        _mrr_source, mrr = best_metric(result, 'mrr@20')
        _ndcg_source, ndcg = best_metric(result, 'ndcg@10')
        _map_source, map_value = best_metric(result, 'map@100')
        lines.append(
            f'| `{run_name}` | {recall:.4f} | {mrr:.4f} | '
            f'{ndcg:.4f} | {map_value:.4f} |'
        )
    return lines


def render_physical_rows(rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = [
        '## Physical Active8 Cost',
        '',
        '| Active run | Recall@100 | NDCG@10 | MAP@100 | '
        'Candidates | SAE posts | BM25 posts | Payload MB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, payload in rows:
        summary = payload['summary']
        lines.append(
            f'| `{label}` | {summary["recall@100"]:.4f} | '
            f'{summary["ndcg@10"]:.4f} | {summary["map@100"]:.4f} | '
            f'{summary["candidate_docs"]:.1f} | '
            f'{summary["sae_postings"]:.1f} | '
            f'{summary["bm25_postings"]:.1f} | '
            f'{summary["payload_bytes"] / 1_000_000.0:.2f} |'
        )
    return lines


def active_sort_key(run_name: str) -> tuple[int, int, str]:
    try:
        doc_part, query_part = run_name.split('-query-')
        doc_active = int(doc_part.removeprefix('doc-'))
        query_active = int(query_part)
        return doc_active, query_active, run_name
    except ValueError:
        return 0, 0, run_name


def render_active_sweep_rows(payload: dict[str, Any]) -> list[str]:
    lines = [
        '## Full15 Active-Budget Sweep',
        '',
        'The same checkpoint was evaluated with multiple query/document '
        'active-row shapes. Each value is the best student-weight result for '
        'that metric.',
        '',
        '| Doc active | Query active | Best Recall@100 | Best MRR@20 | '
        'Best NDCG@10 | Best MAP@100 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for run_name, result in sorted(
        payload['runs'].items(),
        key=lambda item: active_sort_key(item[0]),
    ):
        doc_active = int(result['doc_active_dims'])
        query_active = int(result['query_active_dims'])
        _recall_source, recall = best_metric(result, 'recall@100')
        _mrr_source, mrr = best_metric(result, 'mrr@20')
        _ndcg_source, ndcg = best_metric(result, 'ndcg@10')
        _map_source, map_value = best_metric(result, 'map@100')
        lines.append(
            f'| {doc_active} | {query_active} | {recall:.4f} | '
            f'{mrr:.4f} | {ndcg:.4f} | {map_value:.4f} |'
        )
    lines.extend(
        [
            '',
            'Interpretation:',
            '',
            '- Query 96 remains the safest default. Query 64/80 are useful '
            'cost-biased controls, but they lose enough quality that they '
            'should not become the default.',
            '- Doc128 does not justify its larger payload: it wins tiny '
            'Recall/MRR deltas but loses NDCG/MAP against doc88/query96.',
            '- doc88/query96 remains the best ranking/cost point until a new '
            'training loss produces a better Pareto frontier.',
        ]
    )
    return lines


def render_report(
    *,
    eval_payload: dict[str, Any],
    physical_rows: list[tuple[str, dict[str, Any]]],
    active_sweep_payload: dict[str, Any] | None,
) -> str:
    lines = [
        '# SAE M22 Deployment Sweep Report',
        '',
        'This report keeps quality and physical sparse cost in one place. '
        'Quality rows are full15 apples-to-apples eval-checkpoint results. '
        'Physical rows are native payload C benchmark measurements for the '
        'same active-row deployment points.',
        '',
    ]
    lines.extend(render_quality_rows(eval_payload))
    if physical_rows:
        lines.append('')
        lines.extend(render_physical_rows(physical_rows))
    if active_sweep_payload is not None:
        lines.append('')
        lines.extend(render_active_sweep_rows(active_sweep_payload))
    lines.extend(
        [
            '',
            '## Interpretation Rules',
            '',
            '- Do not promote a row on Recall@100 alone.',
            '- Prefer a row only if ranking quality and physical cost both '
            'move in the same direction.',
            '- Treat five-dataset smoke results as directional; this report '
            'uses full15 quality for promotion decisions.',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    eval_payload = load_json(args.eval_matrix)
    active_sweep_payload = (
        load_json(args.active_sweep)
        if args.active_sweep is not None
        else None
    )
    physical_rows = [
        (label, load_json(path))
        for label, path in (parse_physical_arg(row) for row in args.physical)
    ]
    args.output.write_text(
        render_report(
            eval_payload=eval_payload,
            physical_rows=physical_rows,
            active_sweep_payload=active_sweep_payload,
        ),
        encoding='utf-8',
    )
    print(f'wrote deployment report -> {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
