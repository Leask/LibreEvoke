#!/usr/bin/env python3
"""Run the final fixed additive semantic/lexical rescue capacity gate."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from research_sae_m1540_latent_terms_reproduction import (
    DEFAULT_QUERY_PREFIX,
    init_clearml,
    load_encoder,
    resolve_device,
)
from research_sae_m1543_fixed_budget_complement import (
    evaluate_dataset,
    macro_rows,
    retrieval_gate,
)


SCHEMA = 'm1545_additive_rescue_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--target-cell-size', type=int, default=16)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--route-budget', type=float, default=0.15)
    parser.add_argument('--total-budget', type=float, default=0.20)
    parser.add_argument('--document-active', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--query-prefix', default=DEFAULT_QUERY_PREFIX)
    parser.add_argument('--seed', type=int, default=1545)
    parser.add_argument('--clearml-project', default='II42/M1545')
    parser.add_argument('--clearml-task', default='m1545-additive-rescue')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1545] {message}', flush=True)


def capacity_gate(datasets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    passes = 0
    safe = True
    rows = []
    for dataset in datasets:
        variants = dataset['variants']
        dense_cub = variants['dense_equal_budget']['quality'][
            'candidate_upper_bound'
        ]
        bm25_cub = variants['bm25_equal_budget']['quality'][
            'candidate_upper_bound'
        ]
        union = variants['union_dense_upper']
        union_cub = union['quality']['candidate_upper_bound']
        baseline = max(dense_cub, bm25_cub)
        improvement = union_cub >= baseline + 0.005
        row_safe = union_cub >= baseline - 0.01
        union_safe = union['raw_union_ratio_mean'] <= 0.201
        passed = improvement and union_safe
        passes += int(passed)
        safe &= row_safe and union_safe
        rows.append(
            {
                'dataset': dataset['dataset'],
                'dense_equal_budget_cub': dense_cub,
                'bm25_equal_budget_cub': bm25_cub,
                'union_cub': union_cub,
                'improvement': union_cub - baseline,
                'strict_improvement_pass': improvement,
                'row_safe': row_safe,
                'union_safe': union_safe,
                'pass': passed,
            }
        )
    return {
        'dataset_passes': passes,
        'row_safe': safe,
        'capacity_authorized': passes >= 2 and safe,
        'datasets': rows,
    }


def write_report(payload: Mapping[str, Any], path: Path) -> None:
    lines = [
        '# M1545 Additive Semantic/Lexical Rescue',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"Capacity rows: `{payload['capacity_gate']['dataset_passes']}/3`.",
        f"Capacity authorized: `{payload['capacity_gate']['capacity_authorized']}`.",
        f"Retrieval authorized: `{payload['retrieval_gate']['retrieval_authorized']}`.",
        '',
        '| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Union |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    sources = (
        'dense_equal_budget',
        'bm25_equal_budget',
        'route10_tail256',
        'union_tail256',
        'union_p1_rrf_a0125',
        'union_dense_upper',
    )
    for dataset in payload['datasets']:
        for source in sources:
            row = dataset['variants'][source]
            quality = row['quality']
            lines.append(
                f"| {dataset['dataset']} | {source} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['raw_union_ratio_mean']:.6f} |"
            )
    lines.extend(['', '## Interpretation', '', payload['interpretation']])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    fixed = (
        math.isclose(args.route_budget, 0.15)
        and math.isclose(args.total_budget, 0.20)
        and math.isclose(args.semantic_weight, 0.875)
        and math.isclose(args.bm25_weight, 0.125)
    )
    if not fixed:
        raise ValueError('M1545 fixed additive policy cannot be overridden')
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    task = init_clearml(args)
    tokenizer, encoder = load_encoder(args.model_path, device)
    datasets = []
    names = [value.strip() for value in args.datasets.split(',') if value.strip()]
    for dataset in names:
        datasets.append(
            evaluate_dataset(
                dataset,
                args=args,
                tokenizer=tokenizer,
                encoder=encoder,
                device=device,
            )
        )
    macro = macro_rows(datasets)
    capacity = capacity_gate(datasets)
    retrieval = retrieval_gate(datasets, macro)
    if capacity['capacity_authorized'] and retrieval['retrieval_authorized']:
        decision = 'promote_additive_rescue_to_native_validation'
        interpretation = (
            'The frozen additive candidate source and P1 rank fusion passed. '
            'Reproduce the exact policy through the native index path.'
        )
    elif capacity['capacity_authorized']:
        decision = 'authorize_one_frozen_union_listwise_scorer'
        interpretation = (
            'The additive union creates reliable relevant-document capacity, '
            'but the fixed P1 rank fusion cannot use it safely. One global '
            'constrained listwise scorer over this frozen union is authorized.'
        )
    else:
        decision = 'close_semantic_route_rescue'
        interpretation = (
            'The additive lexical rescue does not create reliable candidate '
            'capacity over equal-budget dense/BM25. Do not train a scorer.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'qrels_usage': 'evaluation_only',
        'datasets': datasets,
        'macro': macro,
        'capacity_gate': capacity,
        'retrieval_gate': retrieval,
        'interpretation': interpretation,
    }
    json_path = args.output_dir / 'summary.json'
    report_path = args.output_dir / 'summary.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    write_report(payload, report_path)
    if task is not None:
        task.upload_artifact('m1545-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
