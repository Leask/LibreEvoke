#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
from pathlib import Path
from typing import Any, Mapping, Sequence

from research_sae_common import write_json
from audit_m1110_candidate_score_profile_replay import (
    METRICS,
    load_jsonl,
    metric_row,
    profile_scores,
)
from audit_m1111_profile_choice_oracle import (
    ALT_PROFILE,
    BASE_PROFILE,
    aggregate,
    delta,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1117 fixed base/alternate blend replay.',
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--steps', type=int, default=20)
    return parser.parse_args()


def weights(steps: int) -> list[float]:
    if steps <= 0:
        return [0.0, 1.0]
    return [index / steps for index in range(steps + 1)]


def blended_scores(
    rows: Sequence[Mapping[str, Any]],
    *,
    weight: float,
) -> dict[str, float]:
    base = profile_scores(rows, profile=BASE_PROFILE)
    alt = profile_scores(rows, profile=ALT_PROFILE)
    doc_ids = set(base) | set(alt)
    return {
        doc_id: (
            (1.0 - weight) * float(base.get(doc_id, 0.0))
            + weight * float(alt.get(doc_id, 0.0))
        )
        for doc_id in doc_ids
    }


def metric_for_weight(
    rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    *,
    weight: float,
    top_k: int,
) -> dict[str, float]:
    labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
    scores = blended_scores(rows, weight=weight)
    ranked = [
        doc_id for doc_id, _score in sorted(
            scores.items(),
            key=lambda item: (float(item[1]), item[0]),
            reverse=True,
        )
    ]
    return metric_row(
        ranked,
        labels,
        relevant_count=int(meta.get('relevant_count', 0)),
        top_k=top_k,
    )


def aggregate_for_split(
    query_meta: Mapping[str, Mapping[str, Any]],
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    split: str,
    weight: float,
    top_k: int,
) -> dict[str, float]:
    rows = []
    for query_key, meta in query_meta.items():
        if meta.get('split') != split:
            continue
        rows.append(
            metric_for_weight(
                candidates.get(query_key, []),
                meta,
                weight=weight,
                top_k=top_k,
            )
        )
    return aggregate(rows)


def score(metrics: Mapping[str, float]) -> tuple[float, float, float, float]:
    return (
        metrics['map_at_100'],
        metrics['ndcg_at_10'],
        metrics['mrr_at_20'],
        metrics['recall_at_100'],
    )


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# ii42 M1117 Fixed Base-Alt Blend Replay',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        f'- Train-selected weight: `{payload["selected_weight"]:.4f}`',
        '',
        '## Heldout Selected Delta Versus Base',
        '',
        '| dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| ---: | ---: | ---: | ---: |',
    ]
    metrics = payload['selected_heldout_delta_vs_base']
    lines.append(
        f'| {metrics["recall_at_100"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} |'
    )
    lines.extend([
        '',
        '## Heldout Grid',
        '',
        '| Weight | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['grid']:
        metrics = row['heldout']
        lines.append(
            f'| {row["weight"]:.4f} | '
            f'{metrics["recall_at_100"]:.6f} | '
            f'{metrics["mrr_at_20"]:.6f} | '
            f'{metrics["ndcg_at_10"]:.6f} | '
            f'{metrics["map_at_100"]:.6f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    query_meta: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(args.query_glob)):
        for row in load_jsonl(Path(path)):
            query_meta[f'{row["dataset"]}::{row["query_id"]}'] = row

    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(glob.glob(args.candidate_glob)):
        for row in load_jsonl(Path(path)):
            candidates[f'{row["dataset"]}::{row["query_id"]}'].append(row)

    grid = []
    for weight in weights(args.steps):
        train = aggregate_for_split(
            query_meta,
            candidates,
            split='train',
            weight=weight,
            top_k=args.top_k,
        )
        heldout = aggregate_for_split(
            query_meta,
            candidates,
            split='heldout',
            weight=weight,
            top_k=args.top_k,
        )
        grid.append({
            'weight': weight,
            'train': train,
            'heldout': heldout,
        })
    selected = max(grid, key=lambda row: score(row['train']))
    base = next(row for row in grid if row['weight'] == 0.0)
    selected_delta = delta(selected['heldout'], base['heldout'])
    verdict = 'pass' if (
        selected_delta['map_at_100'] > 0.001
        and selected_delta['ndcg_at_10'] >= 0.0
        and selected_delta['mrr_at_20'] >= 0.0
        and selected_delta['recall_at_100'] >= 0.0
    ) else 'fail'
    payload = {
        'schema': 'm1117_base_alt_blend_replay_v1',
        'base_profile': BASE_PROFILE,
        'alternate_profile': ALT_PROFILE,
        'metrics': list(METRICS),
        'selected_weight': selected['weight'],
        'selected_train': selected['train'],
        'selected_heldout': selected['heldout'],
        'selected_heldout_delta_vs_base': selected_delta,
        'grid': grid,
        'verdict': verdict,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
