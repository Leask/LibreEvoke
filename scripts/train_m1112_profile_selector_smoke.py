#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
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
    query_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1112 one-feature profile selector smoke.',
    )
    parser.add_argument('--candidate-glob', required=True)
    parser.add_argument('--query-glob', required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    return parser.parse_args()


def profile_metric(
    rows: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
    *,
    profile: str,
    top_k: int,
) -> dict[str, float]:
    labels = {str(row['doc_id']): int(row.get('label', 0)) for row in rows}
    scores = profile_scores(rows, profile=profile)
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


def alt_is_better(
    base: Mapping[str, float],
    alt: Mapping[str, float],
) -> bool:
    return (
        alt['map_at_100'],
        alt['ndcg_at_10'],
        alt['mrr_at_20'],
        alt['recall_at_100'],
    ) > (
        base['map_at_100'],
        base['ndcg_at_10'],
        base['mrr_at_20'],
        base['recall_at_100'],
    )


def candidate_thresholds(values: Sequence[float]) -> list[float]:
    unique = sorted(set(float(value) for value in values))
    if len(unique) <= 32:
        return unique
    indexes = [
        round(index * (len(unique) - 1) / 31)
        for index in range(32)
    ]
    return [unique[index] for index in sorted(set(indexes))]


def train_selector(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    features = sorted(rows[0]['features']) if rows else []
    best: dict[str, Any] | None = None
    for feature in features:
        values = [float(row['features'][feature]) for row in rows]
        for threshold in candidate_thresholds(values):
            for direction in ('ge', 'lt'):
                selected = []
                correct = 0
                for row in rows:
                    value = float(row['features'][feature])
                    choose_alt = value >= threshold if direction == 'ge' else value < threshold
                    selected.append(row['alt'] if choose_alt else row['base'])
                    if choose_alt == bool(row['alt_label']):
                        correct += 1
                metrics = aggregate(selected)
                score = (
                    metrics['map_at_100'],
                    metrics['ndcg_at_10'],
                    metrics['mrr_at_20'],
                    metrics['recall_at_100'],
                    correct / max(1, len(rows)),
                )
                candidate = {
                    'feature': feature,
                    'threshold': threshold,
                    'direction': direction,
                    'train_accuracy': correct / max(1, len(rows)),
                    'train_metrics': metrics,
                    'score': score,
                }
                if best is None or candidate['score'] > best['score']:
                    best = candidate
    if best is None:
        raise ValueError('no selector candidates')
    best.pop('score', None)
    return best


def apply_selector(
    rows: Sequence[Mapping[str, Any]],
    selector: Mapping[str, Any],
) -> list[dict[str, float]]:
    selected: list[dict[str, float]] = []
    feature = str(selector['feature'])
    threshold = float(selector['threshold'])
    direction = str(selector['direction'])
    for row in rows:
        value = float(row['features'][feature])
        choose_alt = value >= threshold if direction == 'ge' else value < threshold
        selected.append(row['alt'] if choose_alt else row['base'])
    return selected


def build_rows(
    query_meta: Mapping[str, Mapping[str, Any]],
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    split: str,
    top_k: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for query_key, meta in query_meta.items():
        if meta.get('split') != split:
            continue
        candidate_rows = candidates.get(query_key, [])
        base = profile_metric(
            candidate_rows,
            meta,
            profile=BASE_PROFILE,
            top_k=top_k,
        )
        alt = profile_metric(
            candidate_rows,
            meta,
            profile=ALT_PROFILE,
            top_k=top_k,
        )
        output.append({
            'query_key': query_key,
            'base': base,
            'alt': alt,
            'alt_label': alt_is_better(base, alt),
            'features': query_features(candidate_rows),
        })
    return output


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# ii42 M1112 Profile Selector Smoke',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        '## Selector',
        '',
        f'- Feature: `{payload["selector"]["feature"]}`',
        f'- Direction: `{payload["selector"]["direction"]}`',
        f'- Threshold: `{payload["selector"]["threshold"]:.6f}`',
        f'- Train accuracy: `{payload["selector"]["train_accuracy"]:.6f}`',
        '',
        '## Heldout Metrics',
        '',
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name in ('base', 'alternate', 'selector', 'oracle'):
        metrics = payload['heldout'][name]
        lines.append(
            f'| `{name}` | '
            f'{metrics["recall_at_100"]:.6f} | '
            f'{metrics["mrr_at_20"]:.6f} | '
            f'{metrics["ndcg_at_10"]:.6f} | '
            f'{metrics["map_at_100"]:.6f} |'
        )
    lines.extend([
        '',
        '## Selector Delta Versus Base',
        '',
        '| dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| ---: | ---: | ---: | ---: |',
    ])
    metrics = payload['selector_delta_vs_base']
    lines.append(
        f'| {metrics["recall_at_100"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} |'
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

    train_rows = build_rows(
        query_meta,
        candidates,
        split='train',
        top_k=args.top_k,
    )
    heldout_rows = build_rows(
        query_meta,
        candidates,
        split='heldout',
        top_k=args.top_k,
    )
    selector = train_selector(train_rows)
    heldout_base = aggregate([row['base'] for row in heldout_rows])
    heldout_alt = aggregate([row['alt'] for row in heldout_rows])
    heldout_selector = aggregate(apply_selector(heldout_rows, selector))
    heldout_oracle = aggregate([
        row['alt'] if row['alt_label'] else row['base']
        for row in heldout_rows
    ])
    selector_delta = delta(heldout_selector, heldout_base)
    verdict = 'pass' if (
        selector_delta['map_at_100'] > 0.002
        and selector_delta['ndcg_at_10'] >= 0.0
        and selector_delta['mrr_at_20'] >= 0.0
        and selector_delta['recall_at_100'] >= 0.0
    ) else 'fail'
    payload = {
        'schema': 'm1112_profile_selector_smoke_v1',
        'base_profile': BASE_PROFILE,
        'alternate_profile': ALT_PROFILE,
        'train_queries': len(train_rows),
        'heldout_queries': len(heldout_rows),
        'selector': selector,
        'heldout': {
            'base': heldout_base,
            'alternate': heldout_alt,
            'selector': heldout_selector,
            'oracle': heldout_oracle,
        },
        'selector_delta_vs_base': selector_delta,
        'oracle_delta_vs_base': delta(heldout_oracle, heldout_base),
        'verdict': verdict,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
