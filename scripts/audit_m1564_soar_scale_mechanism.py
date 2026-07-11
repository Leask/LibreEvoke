#!/usr/bin/env python3
"""Audit whether SOAR access gains amplify on official full FiQA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from research_sae_m1540_latent_terms_reproduction import (
    init_clearml,
    load_encoder,
    resolve_device,
)
from research_sae_m1563_soar_spilled_route import evaluate_dataset


SCHEMA = 'm1564_soar_scale_mechanism_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--nfcorpus-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--target-cell-size', type=int, default=16)
    parser.add_argument('--kmeans-iterations', type=int, default=20)
    parser.add_argument('--soar-lambda', type=float, default=1.0)
    parser.add_argument('--candidate-budget', type=float, default=0.15)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--query-max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument(
        '--query-prefix',
        default='Represent this sentence for searching relevant passages: ',
    )
    parser.add_argument('--seed', type=int, default=1542)
    parser.add_argument('--clearml-project', default='II42/M1564')
    parser.add_argument(
        '--clearml-task',
        default='m1564a-fiqa-full-soar-scale-mechanism',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1564] {message}', flush=True)


def overlap_deltas(dataset: dict[str, Any]) -> dict[str, float]:
    naive = dataset['variants']['centroid_dual']['centroid']
    soar = dataset['variants']['soar_dual']['centroid']
    return {
        field: float(soar[field]) - float(naive[field])
        for field in (
            'dense_overlap_at_10',
            'dense_overlap_at_100',
            'dense_overlap_at_256',
        )
    }


def evaluate_gate(
    dataset: dict[str, Any],
    nfcorpus: dict[str, Any],
) -> dict[str, Any]:
    naive_diagnostics = dataset['diagnostics']['centroid_dual']
    soar_diagnostics = dataset['diagnostics']['soar_dual']
    correlation_ratio = abs(soar_diagnostics['error_correlation']) / max(
        abs(naive_diagnostics['error_correlation']),
        1.0e-12,
    )
    route_rank_ratio = (
        soar_diagnostics['mean_best_route_rank']
        / naive_diagnostics['mean_best_route_rank']
    )
    deltas = overlap_deltas(dataset)
    naive_oracle = dataset['variants']['centroid_dual']['oracle']
    soar_oracle = dataset['variants']['soar_dual']['oracle']
    oracle_o100 = (
        float(soar_oracle['dense_overlap_at_100'])
        - float(naive_oracle['dense_overlap_at_100'])
    )
    nfcorpus_delta = (
        float(
            nfcorpus['macro']['soar_dual']['centroid'][
                'dense_overlap_at_100'
            ]
        )
        - float(
            nfcorpus['macro']['centroid_dual']['centroid'][
                'dense_overlap_at_100'
            ]
        )
    )
    soar = dataset['variants']['soar_dual']['centroid']
    checks = {
        'official_full_root': (
            dataset['documents'] == 57638 and dataset['qrel_queries'] == 648
        ),
        'error_correlation_reduction': correlation_ratio <= 0.80,
        'mean_best_route_rank_reduction': route_rank_ratio <= 0.95,
        'centroid_o100_gain': deltas['dense_overlap_at_100'] >= 0.04,
        'centroid_o256_gain': deltas['dense_overlap_at_256'] >= 0.03,
        'oracle_o100_gain': oracle_o100 >= 0.03,
        'o10_floor': deltas['dense_overlap_at_10'] >= -0.01,
        'scale_amplification': (
            deltas['dense_overlap_at_100'] >= 2.0 * nfcorpus_delta
        ),
        'union': soar['raw_union_ratio_mean'] <= 0.151,
        'reads': soar['posting_read_ratio_mean'] <= 0.301,
    }
    return {
        'passed': all(checks.values()),
        'checks': checks,
        'correlation_ratio': correlation_ratio,
        'mean_best_route_rank_ratio': route_rank_ratio,
        'nfcorpus_o100_gain': nfcorpus_delta,
        'deltas': {
            **deltas,
            'oracle_dense_overlap_at_100': oracle_o100,
        },
    }


def write_report(payload: dict[str, Any], path: Path) -> None:
    dataset = payload['dataset']
    lines = [
        '# M1564 SOAR Scale-Mechanism Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '## Gate',
        '',
        '```json',
        json.dumps(payload['gate'], indent=2, sort_keys=True),
        '```',
        '',
        '## Official FiQA Matrix',
        '',
        '| Source | Policy | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | '
        'MAP@100 | MRR@20 | CUB | Reads |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for source in ('centroid_dual', 'soar_dual'):
        for policy in ('centroid', 'oracle'):
            row = dataset['variants'][source][policy]
            quality = row['quality']
            lines.append(
                f'| {source} | {policy} | '
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_overlap_at_256']:.6f} | "
                f"{quality['recall_at_100']:.6f} | "
                f"{quality['ndcg_at_10']:.6f} | "
                f"{quality['map_at_100']:.6f} | "
                f"{quality['mrr_at_20']:.6f} | "
                f"{quality['candidate_upper_bound']:.6f} | "
                f"{row['posting_read_ratio_mean']:.6f} |"
            )
    lines.extend(
        [
            '',
            '## Geometry',
            '',
            '```json',
            json.dumps(dataset['diagnostics'], indent=2, sort_keys=True),
            '```',
            '',
            '## Interpretation',
            '',
            payload['interpretation'],
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.time()
    if args.datasets != 'fiqa':
        raise ValueError('M1564 scale gate is fixed to official FiQA')
    if args.soar_lambda != 1.0 or args.candidate_budget != 0.15:
        raise ValueError('M1564 requires lambda=1 and candidate-budget=0.15')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = resolve_device(args.device)
    task = init_clearml(args)
    tokenizer, encoder = load_encoder(args.model_path, device)
    dataset = evaluate_dataset(
        'fiqa',
        args=args,
        tokenizer=tokenizer,
        encoder=encoder,
        device=device,
    )
    nfcorpus = json.loads(
        args.nfcorpus_summary.read_text(encoding='utf-8')
    )
    gate = evaluate_gate(dataset, nfcorpus)
    if gate['passed']:
        decision = 'authorize_official_scifact_replication'
        interpretation = (
            'SOAR access gains amplify on official full FiQA while the '
            'corpus-only geometry and costs remain valid. Replicate the '
            'unchanged source on official SciFact before promotion.'
        )
    else:
        decision = 'stop_soar_after_scale_audit'
        interpretation = (
            'The official full corpus does not produce the predeclared '
            'scale amplification. Preserve SOAR as a useful geometric '
            'finding, but do not train or productize this source.'
        )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'elapsed_seconds': time.time() - started,
        'literature_basis': 'arXiv:2404.00774',
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'dataset': dataset,
        'gate': gate,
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
        task.upload_artifact('m1564-summary', artifact_object=str(json_path))
        task.close()
    log(f"decision={decision} elapsed={payload['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
