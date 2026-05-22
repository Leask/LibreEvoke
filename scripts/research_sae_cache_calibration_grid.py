#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from research_sae_m80_sparse_preservation import (
    SparsePreservationSAE,
    evaluate,
    load_dense_cache_split,
    required_document_ids,
    required_query_ids,
)
from research_sae_m80_trainable_dense_student import (
    choose_device,
    load_candidate_rows,
)
from research_sae_common import ensure_dir, write_json


DEFAULT_CONFIGS = [
    'baseline:0,0,0,0',
    'rawp001:0.001,0,0,0',
    'rawp003:0.003,0,0,0',
    'rawp005:0.005,0,0,0',
    'rawp007:0.007,0,0,0',
    'rawp010:0.010,0,0,0',
    'rawm001:-0.001,0,0,0',
    'overm002:0,-0.02,0,0',
    'overp002:0,0.02,0,0',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate sparse scoring calibration using dense caches.',
    )
    parser.add_argument('--corpus-dir', type=Path, required=True)
    parser.add_argument('--sparse-checkpoint', type=Path, required=True)
    parser.add_argument('--dense-cache-dir', type=Path, action='append', default=[])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--candidate-batch-rows', type=int, default=32)
    parser.add_argument('--split', default='eval', choices=['eval', 'all'])
    parser.add_argument('--config', action='append', default=[])
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def parse_config(raw: str) -> dict[str, float | str]:
    name, _, values = raw.partition(':')
    if not name or not values:
        raise ValueError(f'invalid config: {raw}')
    parts = [float(part.strip()) for part in values.split(',')]
    if len(parts) != 4:
        raise ValueError(f'config needs four weights: {raw}')
    return {
        'name': name,
        'raw_dot_weight': parts[0],
        'overlap_weight': parts[1],
        'doc_norm_weight': parts[2],
        'doc_mass_weight': parts[3],
    }


def family_tax(metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
    out = {}
    for family, payload in metrics.get('by_family', {}).items():
        dense = payload.get('dense', {})
        sparse = payload.get('sparse', {})
        out[family] = {
            key: float(sparse.get(key, 0.0)) - float(dense.get(key, 0.0))
            for key in sorted(set(dense) | set(sparse))
        }
    return out


def gate_failures(metrics: dict[str, Any]) -> list[str]:
    tax = metrics['sparse_tax']
    failures = []
    if tax.get('recall_at_10', -999.0) < -0.006:
        failures.append('overall_recall')
    if tax.get('mrr', -999.0) < -0.020:
        failures.append('overall_mrr')
    if tax.get('ndcg_at_10', -999.0) < -0.015:
        failures.append('overall_ndcg')
    for family, tax_values in family_tax(metrics).items():
        if tax_values.get('ndcg_at_10', -999.0) < -0.020:
            failures.append(f'{family}_ndcg')
        if tax_values.get('recall_at_10', -999.0) < -0.010:
            failures.append(f'{family}_recall')
    return failures


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    if not args.dense_cache_dir:
        raise ValueError('at least one --dense-cache-dir is required')

    rows = load_candidate_rows(args.corpus_dir / 'candidate_rows.jsonl')
    if args.split == 'eval':
        rows = [row for row in rows if row.split != 'train'] or rows
    doc_required = required_document_ids(rows)
    query_required = required_query_ids(rows)

    doc_vectors = load_dense_cache_split(
        args.dense_cache_dir,
        label='documents',
        required_ids=doc_required,
        fill_limit=len(doc_required),
    )
    query_vectors = load_dense_cache_split(
        args.dense_cache_dir,
        label='queries',
        required_ids=query_required,
        fill_limit=len(query_required),
    )

    checkpoint = torch.load(
        args.sparse_checkpoint,
        map_location='cpu',
        weights_only=False,
    )
    checkpoint_args = checkpoint['arguments']
    device = choose_device(args.device)
    model = SparsePreservationSAE(
        input_dim=int(checkpoint['input_dim']),
        latent_dims=int(checkpoint_args['latent_dims']),
        active_dims=int(checkpoint_args['active_dims']),
    ).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    configs = [parse_config(value) for value in (args.config or DEFAULT_CONFIGS)]
    results = []
    for config in configs:
        eval_args = argparse.Namespace(**checkpoint_args)
        eval_args.candidate_batch_rows = args.candidate_batch_rows
        eval_args.score_raw_dot_weight = float(config['raw_dot_weight'])
        eval_args.score_overlap_weight = float(config['overlap_weight'])
        eval_args.score_doc_norm_weight = float(config['doc_norm_weight'])
        eval_args.score_doc_mass_weight = float(config['doc_mass_weight'])
        metrics = evaluate(
            model,
            rows,
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
            args=eval_args,
            device=device,
        )
        failures = gate_failures(metrics)
        row = {
            'name': config['name'],
            'weights': {
                key: config[key]
                for key in [
                    'raw_dot_weight',
                    'overlap_weight',
                    'doc_norm_weight',
                    'doc_mass_weight',
                ]
            },
            'passed': not failures,
            'failures': failures,
            'overall_tax': metrics['sparse_tax'],
            'by_family_tax': family_tax(metrics),
        }
        results.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    payload = {
        'rows': len(rows),
        'sparse_checkpoint': str(args.sparse_checkpoint),
        'arguments': json_safe(vars(args)),
        'results': results,
    }
    write_json(args.output_dir / 'metrics.json', payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
