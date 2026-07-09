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
from audit_m1111_profile_choice_oracle import aggregate, delta


PROFILES = (
    'lexical',
    'additive_atom_0.25',
    'additive_atom_0.5',
    'additive_atom_0.75',
    'additive_atom_1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M1119 fixed additive-alpha profile summary.',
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


def load_data(
    candidate_glob: str,
    query_glob: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    query_meta: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(query_glob)):
        for row in load_jsonl(Path(path)):
            query_meta[f'{row["dataset"]}::{row["query_id"]}'] = row

    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(glob.glob(candidate_glob)):
        for row in load_jsonl(Path(path)):
            candidates[f'{row["dataset"]}::{row["query_id"]}'].append(row)
    return query_meta, candidates


def summarize(
    query_meta: Mapping[str, Mapping[str, Any]],
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    split: str,
    top_k: int,
) -> dict[str, Any]:
    metrics_by_dataset: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for query_key, meta in query_meta.items():
        if meta.get('split') != split:
            continue
        dataset = str(meta['dataset'])
        rows = candidates.get(query_key, [])
        for profile in PROFILES:
            metrics_by_dataset[dataset][profile].append(
                profile_metric(rows, meta, profile=profile, top_k=top_k),
            )
    by_dataset: dict[str, dict[str, dict[str, float]]] = {}
    for dataset, profile_rows in metrics_by_dataset.items():
        by_dataset[dataset] = {
            profile: aggregate(rows)
            for profile, rows in profile_rows.items()
        }
    macro = {
        profile: aggregate([
            by_dataset[dataset][profile]
            for dataset in sorted(by_dataset)
        ])
        for profile in PROFILES
    }
    delta_vs_lexical = {
        profile: delta(metrics, macro['lexical'])
        for profile, metrics in macro.items()
        if profile != 'lexical'
    }
    delta_vs_additive_05 = {
        profile: delta(metrics, macro['additive_atom_0.5'])
        for profile, metrics in macro.items()
        if profile != 'additive_atom_0.5'
    }
    return {
        'macro': macro,
        'by_dataset': by_dataset,
        'delta_vs_lexical': delta_vs_lexical,
        'delta_vs_additive_0.5': delta_vs_additive_05,
    }


def best_profile(summary: Mapping[str, Any]) -> str:
    return max(
        PROFILES,
        key=lambda profile: (
            summary['macro'][profile]['map_at_100'],
            summary['macro'][profile]['ndcg_at_10'],
            summary['macro'][profile]['mrr_at_20'],
            summary['macro'][profile]['recall_at_100'],
        ),
    )


def render_markdown(payload: Mapping[str, Any], path: Path) -> None:
    heldout = payload['heldout']
    lines = [
        '# ii42 M1119 Fixed Additive-Alpha Profile Summary',
        '',
        f'Verdict: `{payload["verdict"]}`',
        '',
        f'- Best heldout profile: `{payload["best_heldout_profile"]}`',
        '',
        '## Heldout Macro',
        '',
        '| Profile | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for profile, metrics in sorted(
        heldout['macro'].items(),
        key=lambda item: (
            item[1]['map_at_100'],
            item[1]['ndcg_at_10'],
            item[1]['mrr_at_20'],
            item[1]['recall_at_100'],
        ),
        reverse=True,
    ):
        lines.append(
            f'| `{profile}` | '
            f'{metrics["recall_at_100"]:.6f} | '
            f'{metrics["mrr_at_20"]:.6f} | '
            f'{metrics["ndcg_at_10"]:.6f} | '
            f'{metrics["map_at_100"]:.6f} |'
        )
    lines.extend([
        '',
        '## Heldout Delta Versus Additive 0.5',
        '',
        '| Profile | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for profile, metrics in heldout['delta_vs_additive_0.5'].items():
        lines.append(
            f'| `{profile}` | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} |'
        )
    lines.extend([
        '',
        '## Per Dataset Heldout Delta: Additive 0.25 vs 0.5',
        '',
        '| Dataset | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset, profiles in sorted(heldout['by_dataset'].items()):
        metrics = delta(
            profiles['additive_atom_0.25'],
            profiles['additive_atom_0.5'],
        )
        lines.append(
            f'| `{dataset}` | '
            f'{metrics["recall_at_100"]:+.6f} | '
            f'{metrics["mrr_at_20"]:+.6f} | '
            f'{metrics["ndcg_at_10"]:+.6f} | '
            f'{metrics["map_at_100"]:+.6f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    query_meta, candidates = load_data(args.candidate_glob, args.query_glob)
    train = summarize(query_meta, candidates, split='train', top_k=args.top_k)
    heldout = summarize(query_meta, candidates, split='heldout', top_k=args.top_k)
    best = best_profile(heldout)
    delta_025 = heldout['delta_vs_additive_0.5']['additive_atom_0.25']
    verdict = 'promote_alpha_025_candidate' if (
        best == 'additive_atom_0.25'
        and delta_025['map_at_100'] > 0.005
        and delta_025['ndcg_at_10'] > 0.005
        and delta_025['mrr_at_20'] > 0.005
        and delta_025['recall_at_100'] > -0.02
    ) else 'keep_alpha_05_baseline'
    payload = {
        'schema': 'm1119_fixed_alpha_profile_summary_v1',
        'profiles': list(PROFILES),
        'train': train,
        'heldout': heldout,
        'best_heldout_profile': best,
        'verdict': verdict,
    }
    write_json(args.output_json, payload)
    render_markdown(payload, args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
