#!/usr/bin/env python3
"""Audit exact dense and BM25 complementarity at a fixed candidate budget."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from audit_m1520_ursi_posting_surface import (
    load_qrels,
    load_rankings,
    mean_fields,
    quality_metrics,
)
from research_sae_m1541_pooled_dense_posting_capacity import overlap


SCHEMA = 'm1546_exact_hybrid_capacity_v1'
POLICIES = {
    'rrf_equal': (0.5, 0.5),
    'rrf_p1_a0125': (0.875, 0.125),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--total-k', type=int, default=256)
    parser.add_argument(
        '--semantic-prefixes',
        default='128,160,192,224,240',
    )
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--clearml-project', default='II42/M1546')
    parser.add_argument('--clearml-task', default='m1546-exact-hybrid-capacity')
    return parser.parse_args()


def parse_int_csv(raw: str) -> list[int]:
    values = sorted({int(value.strip()) for value in raw.split(',') if value.strip()})
    if not values or any(value <= 0 for value in values):
        raise ValueError('semantic prefixes must be positive integers')
    return values


def fixed_union(
    dense: Sequence[str],
    bm25: Sequence[str],
    *,
    semantic_prefix: int,
    total_k: int,
) -> list[str]:
    """Fill one fixed budget with a dense prefix then unique BM25 rows."""
    selected = list(dict.fromkeys(dense[:semantic_prefix]))
    seen = set(selected)
    for document in bm25:
        if len(selected) >= total_k:
            break
        if document in seen:
            continue
        selected.append(document)
        seen.add(document)
    return selected


def weighted_rrf_ranking(
    candidates: Sequence[str],
    dense: Sequence[str],
    bm25: Sequence[str],
    *,
    dense_weight: float,
    bm25_weight: float,
    rrf_k: float,
) -> list[str]:
    dense_ranks = {
        document: rank for rank, document in enumerate(dense, start=1)
    }
    bm25_ranks = {
        document: rank for rank, document in enumerate(bm25, start=1)
    }

    def score(document: str) -> float:
        value = 0.0
        if document in dense_ranks:
            value += dense_weight / (rrf_k + dense_ranks[document])
        if document in bm25_ranks:
            value += bm25_weight / (rrf_k + bm25_ranks[document])
        return value

    return sorted(candidates, key=lambda document: (-score(document), document))


def metric_row(
    ranking: Sequence[str],
    candidates: Sequence[str],
    dense: Sequence[str],
    qrel: dict[str, float],
) -> dict[str, Any]:
    quality = quality_metrics(ranking, set(candidates), qrel)
    quality['candidate_upper_bound'] = quality['touched_upper_bound']
    return {
        'quality': quality,
        'dense_overlap_at_10': overlap(ranking, dense, 10),
        'dense_overlap_at_100': overlap(ranking, dense, 100),
        'candidate_count': len(candidates),
    }


def mean_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        'quality': mean_fields([row['quality'] for row in rows]),
        'dense_overlap_at_10': statistics.fmean(
            row['dense_overlap_at_10'] for row in rows
        ),
        'dense_overlap_at_100': statistics.fmean(
            row['dense_overlap_at_100'] for row in rows
        ),
        'candidate_count': statistics.fmean(
            row['candidate_count'] for row in rows
        ),
    }


def evaluate_dataset(
    dataset: str,
    *,
    reference_root: Path,
    total_k: int,
    semantic_prefixes: Sequence[int],
    rrf_k: float,
) -> dict[str, Any]:
    dataset_root = reference_root / dataset
    qrels = load_qrels(dataset_root / 'quality_qrels.json', dataset)
    dense = load_rankings(dataset_root / 'dense_rankings.jsonl', dataset)
    bm25 = load_rankings(dataset_root / 'bm25_rankings.jsonl', dataset)
    query_ids = sorted(qrels)
    missing_dense = sorted(set(query_ids) - set(dense))
    missing_bm25 = sorted(set(query_ids) - set(bm25))
    if missing_dense or missing_bm25:
        raise ValueError(
            f'{dataset}: missing dense={missing_dense[:3]} '
            f'bm25={missing_bm25[:3]}'
        )
    if any(len(dense[query_id]) < total_k for query_id in query_ids):
        raise ValueError(f'{dataset}: dense rankings are shorter than total-k')

    rows: dict[str, list[dict[str, Any]]] = {
        'dense': [],
        'bm25': [],
    }
    for prefix in semantic_prefixes:
        for policy in POLICIES:
            rows[f'dense{prefix}_{policy}'] = []

    lexical_added: dict[str, list[float]] = {
        str(prefix): [] for prefix in semantic_prefixes
    }
    for query_id in query_ids:
        dense_row = dense[query_id]
        bm25_row = bm25[query_id]
        qrel = qrels[query_id]
        dense_candidates = dense_row[:total_k]
        bm25_candidates = bm25_row[:total_k]
        rows['dense'].append(
            metric_row(dense_candidates, dense_candidates, dense_row, qrel)
        )
        rows['bm25'].append(
            metric_row(bm25_candidates, bm25_candidates, dense_row, qrel)
        )
        for prefix in semantic_prefixes:
            candidates = fixed_union(
                dense_row,
                bm25_row,
                semantic_prefix=prefix,
                total_k=total_k,
            )
            lexical_added[str(prefix)].append(
                float(max(0, len(candidates) - prefix))
            )
            for policy, (dense_weight, bm25_weight) in POLICIES.items():
                ranking = weighted_rrf_ranking(
                    candidates,
                    dense_row,
                    bm25_row,
                    dense_weight=dense_weight,
                    bm25_weight=bm25_weight,
                    rrf_k=rrf_k,
                )
                rows[f'dense{prefix}_{policy}'].append(
                    metric_row(ranking, candidates, dense_row, qrel)
                )
    return {
        'dataset': dataset,
        'queries': len(query_ids),
        'variants': {name: mean_rows(values) for name, values in rows.items()},
        'lexical_added_mean': {
            prefix: statistics.fmean(values)
            for prefix, values in lexical_added.items()
        },
    }


def macro_rows(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        name: mean_rows([dataset['variants'][name] for dataset in datasets])
        for name in datasets[0]['variants']
    }


def capacity_gate(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
    semantic_prefixes: Sequence[int],
) -> dict[str, Any]:
    prefixes = []
    for prefix in semantic_prefixes:
        variant = f'dense{prefix}_rrf_p1_a0125'
        rows = []
        row_safe = True
        non_ceiling_wins = 0
        for dataset in datasets:
            dense_cub = dataset['variants']['dense']['quality'][
                'candidate_upper_bound'
            ]
            bm25_cub = dataset['variants']['bm25']['quality'][
                'candidate_upper_bound'
            ]
            union_cub = dataset['variants'][variant]['quality'][
                'candidate_upper_bound'
            ]
            baseline = max(dense_cub, bm25_cub)
            improvement = union_cub - baseline
            safe = improvement >= -0.005
            ceiling = baseline >= 0.98
            win = not ceiling and improvement >= 0.005
            row_safe &= safe
            non_ceiling_wins += int(win)
            rows.append(
                {
                    'dataset': dataset['dataset'],
                    'baseline_cub': baseline,
                    'union_cub': union_cub,
                    'improvement': improvement,
                    'ceiling_row': ceiling,
                    'row_safe': safe,
                    'non_ceiling_win': win,
                }
            )
        dense_macro = macro['dense']['quality']['candidate_upper_bound']
        bm25_macro = macro['bm25']['quality']['candidate_upper_bound']
        baseline_macro = max(dense_macro, bm25_macro)
        union_macro = macro[variant]['quality']['candidate_upper_bound']
        macro_gain = union_macro - baseline_macro
        passed = row_safe and non_ceiling_wins >= 1 and macro_gain >= 0.002
        prefixes.append(
            {
                'semantic_prefix': prefix,
                'macro_baseline_cub': baseline_macro,
                'macro_union_cub': union_macro,
                'macro_gain': macro_gain,
                'non_ceiling_wins': non_ceiling_wins,
                'row_safe': row_safe,
                'pass': passed,
                'datasets': rows,
            }
        )
    passing = [row for row in prefixes if row['pass']]
    selected = max(
        passing,
        key=lambda row: (row['macro_gain'], row['semantic_prefix']),
        default=None,
    )
    return {
        'capacity_authorized': selected is not None,
        'selected_semantic_prefix': (
            selected['semantic_prefix'] if selected is not None else None
        ),
        'prefixes': prefixes,
    }


def retrieval_gate(
    datasets: Sequence[dict[str, Any]],
    macro: Mapping[str, Any],
    semantic_prefix: int | None,
) -> dict[str, Any]:
    if semantic_prefix is None:
        return {
            'retrieval_authorized': False,
            'selected_policy': None,
            'policies': [],
        }
    policies = []
    for policy in POLICIES:
        variant = f'dense{semantic_prefix}_{policy}'
        fusion = macro[variant]['quality']
        dense = macro['dense']['quality']
        bm25 = macro['bm25']['quality']
        best = {
            metric: max(dense[metric], bm25[metric])
            for metric in (
                'ndcg_at_10',
                'map_at_100',
                'recall_at_100',
                'mrr_at_20',
            )
        }
        checks = {
            'recall_improves': fusion['recall_at_100'] > best['recall_at_100'],
            'map_improves': fusion['map_at_100'] > best['map_at_100'],
            'ndcg_floor': fusion['ndcg_at_10'] >= 0.98 * best['ndcg_at_10'],
            'mrr_floor': fusion['mrr_at_20'] >= 0.98 * best['mrr_at_20'],
        }
        row_safe = True
        for dataset in datasets:
            fusion_row = dataset['variants'][variant]['quality']
            dense_row = dataset['variants']['dense']['quality']
            bm25_row = dataset['variants']['bm25']['quality']
            row_safe &= (
                fusion_row['recall_at_100']
                >= 0.90
                * max(
                    dense_row['recall_at_100'],
                    bm25_row['recall_at_100'],
                )
                and fusion_row['ndcg_at_10']
                >= 0.90
                * max(dense_row['ndcg_at_10'], bm25_row['ndcg_at_10'])
            )
        passed = all(checks.values()) and row_safe
        policies.append(
            {
                'policy': policy,
                **checks,
                'all_rows_safe': row_safe,
                'pass': passed,
            }
        )
    passing = [row for row in policies if row['pass']]
    return {
        'retrieval_authorized': bool(passing),
        'selected_policy': passing[0]['policy'] if passing else None,
        'policies': policies,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1546 Exact Dense/BM25 Hybrid Capacity',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"Capacity authorized: `{payload['capacity_gate']['capacity_authorized']}`.",
        'Selected semantic prefix: '
        f"`{payload['capacity_gate']['selected_semantic_prefix']}`.",
        f"Retrieval authorized: `{payload['retrieval_gate']['retrieval_authorized']}`.",
        '',
        '## Fixed-Budget Frontier',
        '',
        '| Dense prefix | Macro baseline CUB | Union CUB | Delta | Non-ceiling wins | Safe | Pass |',
        '| ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for row in payload['capacity_gate']['prefixes']:
        lines.append(
            f"| {row['semantic_prefix']} | {row['macro_baseline_cub']:.6f} | "
            f"{row['macro_union_cub']:.6f} | {row['macro_gain']:+.6f} | "
            f"{row['non_ceiling_wins']} | {row['row_safe']} | {row['pass']} |"
        )
    lines.extend(
        [
            '',
            '## Per-Dataset Metrics',
            '',
            '| Dataset | Variant | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Candidates |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset in payload['datasets']:
        for name, row in dataset['variants'].items():
            quality = row['quality']
            lines.append(
                f"| {dataset['dataset']} | {name} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['candidate_count']:.1f} |"
            )
    lines.extend(['', '## Interpretation', '', payload['interpretation']])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def init_clearml(args: argparse.Namespace) -> Any | None:
    try:
        from clearml import Task
    except ImportError:
        return None
    task = Task.init(
        project_name=args.clearml_project,
        task_name=args.clearml_task,
        reuse_last_task_id=False,
    )
    task.connect(vars(args), name='m1546')
    return task


def main() -> None:
    args = parse_args()
    semantic_prefixes = parse_int_csv(args.semantic_prefixes)
    if args.total_k != 256:
        raise ValueError('M1546 contract fixes total-k at 256')
    if any(prefix >= args.total_k for prefix in semantic_prefixes):
        raise ValueError('semantic prefixes must be below total-k')
    if not 1.0 <= args.rrf_k <= 1000.0:
        raise ValueError('rrf-k must be in [1, 1000]')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.time()
    task = init_clearml(args)
    names = [value.strip() for value in args.datasets.split(',') if value.strip()]
    datasets = [
        evaluate_dataset(
            dataset,
            reference_root=args.reference_root,
            total_k=args.total_k,
            semantic_prefixes=semantic_prefixes,
            rrf_k=args.rrf_k,
        )
        for dataset in names
    ]
    macro = macro_rows(datasets)
    capacity = capacity_gate(datasets, macro, semantic_prefixes)
    retrieval = retrieval_gate(
        datasets,
        macro,
        capacity['selected_semantic_prefix'],
    )
    if capacity['capacity_authorized'] and retrieval['retrieval_authorized']:
        decision = 'promote_fixed_rrf_to_native_validation'
        interpretation = (
            'Exact dense and BM25 candidates add row-safe capacity, and a '
            'predeclared RRF policy can use it. Reproduce this exact policy '
            'through the native PostgreSQL and VectorChord path.'
        )
    elif capacity['capacity_authorized']:
        decision = 'promote_candidate_union_to_native_validation'
        interpretation = (
            'Exact dense and BM25 candidates add row-safe capacity, but the '
            'predeclared RRF policies cannot rank it safely. Validate candidate '
            'identity through the native path before authorizing one global '
            'constrained scorer.'
        )
    else:
        decision = 'close_exact_hybrid_at_equal_budget'
        interpretation = (
            'Exact dense and BM25 candidates do not add reliable capacity at '
            'the fixed total budget. Do not train a scorer on this source.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only_after_candidate_generation',
        'policies': POLICIES,
        'datasets': datasets,
        'macro': macro,
        'capacity_gate': capacity,
        'retrieval_gate': retrieval,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1546-summary', artifact_object=str(json_path))
        task.close()
    print(
        f"[m1546] decision={decision} "
        f"elapsed={payload['elapsed_seconds']:.1f}s",
        flush=True,
    )


if __name__ == '__main__':
    main()
