#!/usr/bin/env python3
"""Run the M1691 full-candidate ordering/cost gate on an M1700 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


SCHEMA = 'm1700_ordering_cost_gate_v1'
COST_METRICS = ('mean_nonzero', 'p95_nonzero', 'max_df_ratio', 'flops')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--baseline-summary', type=Path, required=True)
    parser.add_argument('--candidate-model', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=2048)
    parser.add_argument('--candidate-count', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--score-scale', type=float, default=30.0)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def safe_ratio(value: float, baseline: float) -> float:
    if baseline <= 0.0:
        return 1.0 if value <= baseline else float('inf')
    return value / baseline


def cost_ratios(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    surfaces = {}
    values = []
    for surface in ('queries', 'documents'):
        metrics = {}
        for name in COST_METRICS:
            ratio = safe_ratio(
                float(candidate[surface][name]),
                float(baseline[surface][name]),
            )
            metrics[name] = ratio
            values.append(ratio)
        surfaces[surface] = metrics
    return {
        'surfaces': surfaces,
        'maximum_ratio': max(values),
    }


def gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    costs = cost_ratios(baseline['cost'], candidate['cost'])
    checks = {
        'finite': bool(candidate['finite']),
        'top1_floor': (
            candidate['top1_agreement']
            >= baseline['top1_agreement'] - 0.005
        ),
        'pairwise_floor': (
            candidate['pairwise_agreement']
            >= baseline['pairwise_agreement'] - 0.005
        ),
        'spearman_floor': (
            candidate['row_spearman'] >= baseline['row_spearman'] - 0.005
        ),
        'kl_ratio_floor': (
            candidate['normalized_kl']
            <= 1.10 * baseline['normalized_kl']
        ),
        'cost_floor': costs['maximum_ratio'] <= 1.15,
    }
    return {
        'pass': all(checks.values()),
        'checks': checks,
        'cost_ratios': costs,
        'deltas': {
            name: float(candidate[name]) - float(baseline[name])
            for name in (
                'normalized_kl',
                'top1_agreement',
                'pairwise_agreement',
                'row_spearman',
            )
        },
    }


def render(payload: Mapping[str, Any]) -> str:
    baseline = payload['baseline']
    candidate = payload['candidate']
    return '\n'.join(
        [
            '# M1700 M1691 Ordering And Cost Gate',
            '',
            f"Decision: **{payload['decision']}**",
            '',
            '| Metric | Root | Candidate | Delta |',
            '| --- | ---: | ---: | ---: |',
            f"| normalized KL | {baseline['normalized_kl']:.6f} | "
            f"{candidate['normalized_kl']:.6f} | "
            f"{payload['gate']['deltas']['normalized_kl']:+.6f} |",
            f"| top1 | {baseline['top1_agreement']:.6f} | "
            f"{candidate['top1_agreement']:.6f} | "
            f"{payload['gate']['deltas']['top1_agreement']:+.6f} |",
            f"| pairwise | {baseline['pairwise_agreement']:.6f} | "
            f"{candidate['pairwise_agreement']:.6f} | "
            f"{payload['gate']['deltas']['pairwise_agreement']:+.6f} |",
            f"| Spearman | {baseline['row_spearman']:.6f} | "
            f"{candidate['row_spearman']:.6f} | "
            f"{payload['gate']['deltas']['row_spearman']:+.6f} |",
            '',
            f"Maximum sparse-cost ratio: "
            f"`{payload['gate']['cost_ratios']['maximum_ratio']:.6f}`",
            '',
        ]
    )


def main() -> None:
    import torch

    from audit_m1690_full_candidate_teacher import load_rows, unique_documents
    from train_m1690_paired_sparse_kd import (
        evaluate,
        load_model,
        source_signature,
    )

    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.rows != 2048 or args.candidate_count != 100:
        raise ValueError('M1700 ordering gate is locked to full 2048x100')
    baseline_payload = load_json(args.baseline_summary)
    allowed_baseline_schemas = {
        'm1690_paired_sparse_kd_v1',
        'm1691_paper_schedule_sparse_kd_v1',
    }
    if baseline_payload.get('schema') not in allowed_baseline_schemas:
        raise ValueError('unexpected M1691 baseline schema')
    baseline = baseline_payload['evaluations'][0]['metrics']
    rows = load_rows(
        args.validation_data,
        offset=0,
        limit=args.rows,
        candidate_count=args.candidate_count,
    )
    queries = [row.query for row in rows]
    documents, offsets = unique_documents(rows)
    reference = np.asarray(
        [row.cross_scores for row in rows],
        dtype=np.float32,
    )
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    tokenizer, model = load_model(args.candidate_model, device)
    candidate, scores = evaluate(
        model,
        tokenizer,
        query_texts=queries,
        document_texts=documents,
        candidate_offsets=offsets,
        cross_scores=reference,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        score_scale=args.score_scale,
    )
    result_gate = gate(baseline, candidate)
    args.output_dir.mkdir(parents=True)
    score_path = args.output_dir / 'candidate-scores.npz'
    np.savez_compressed(score_path, candidate_scores=scores)
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_native_shared3'
            if result_gate['pass'] else 'stop_before_native_retrieval'
        ),
        'config': {
            **vars(args),
            'validation_data': source_signature(args.validation_data),
            'baseline_summary': source_signature(args.baseline_summary),
            'candidate_model': str(args.candidate_model.resolve()),
            'output_dir': str(args.output_dir.resolve()),
            'device_resolved': str(device),
        },
        'baseline': baseline,
        'candidate': candidate,
        'gate': result_gate,
        'scores': {
            **source_signature(score_path),
            'array_sha256': hashlib.sha256(
                scores.tobytes(order='C')
            ).hexdigest(),
        },
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(payload['decision'])


if __name__ == '__main__':
    main()
