#!/usr/bin/env python3
"""Replay locked M1610A checkpoints across query beams and read caps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from train_m1610_hierarchical_path_source import (
    HierarchicalPathIndexer,
    evaluate_source,
    load_pool,
    parse_read_ratios,
)
from train_m1600_balanced_discrete_posting import resolve_device


SCHEMA = 'm1610_path_budget_replay_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-cache', type=Path, required=True)
    parser.add_argument('--initial-checkpoint', type=Path, required=True)
    parser.add_argument('--selected-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--beams', default='256,512,1024,2048')
    parser.add_argument('--read-ratios', default='0.075,0.15')
    return parser.parse_args()


def parse_beams(raw: str) -> tuple[int, ...]:
    values = tuple(int(value.strip()) for value in raw.split(',') if value)
    if not values or any(value <= 0 for value in values):
        raise ValueError('beams must be positive')
    return values


def load_model(
    path: Path,
    *,
    device: torch.device,
) -> HierarchicalPathIndexer:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    config = payload['config']
    model = HierarchicalPathIndexer(
        int(payload['dimension']),
        depth=int(config['depth']),
        branching=int(config['branching']),
        logit_scale=float(config['logit_scale']),
    ).to(device)
    model.load_state_dict(payload['model'])
    model.eval()
    return model


def render(summary: dict[str, Any]) -> str:
    lines = [
        '# M1610A Matched-Budget Replay',
        '',
        f"Decision: **{summary['decision']}**.",
        '',
        '| Beam | Cap | Checkpoint | O@10 | O@100 | O@256 | Reads | Max DF |',
        '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for beam, checkpoints in summary['replay'].items():
        for checkpoint, rows in checkpoints.items():
            for ratio, row in rows.items():
                lines.append(
                    f'| {beam} | {ratio}x | {checkpoint} | '
                    f"{row['dense_overlap_at_10']:.6f} | "
                    f"{row['dense_overlap_at_100']:.6f} | "
                    f"{row['dense_overlap_at_256']:.6f} | "
                    f"{row['posting_read_ratio']:.6f}x | "
                    f"{row['max_df_ratio']:.6f} |"
                )
    lines.extend(
        [
            '',
            '## Gate',
            '',
            '```json',
            json.dumps(summary['gate'], indent=2, sort_keys=True),
            '```',
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    beams = parse_beams(args.beams)
    ratios = parse_read_ratios(args.read_ratios)
    pool = load_pool(args.validation_cache)
    device = resolve_device(args.device)
    models = {
        'initial': load_model(args.initial_checkpoint, device=device),
        'selected': load_model(args.selected_checkpoint, device=device),
    }
    replay = {}
    for beam in beams:
        replay[str(beam)] = {}
        for name, model in models.items():
            replay[str(beam)][name] = evaluate_source(
                model,
                pool,
                device=device,
                read_ratios=ratios,
                beam_size=beam,
            )
    largest = replay[str(max(beams))]
    per_ratio = {}
    for ratio in ratios:
        key = f'{ratio:.3f}'
        initial = largest['initial'][key]
        selected = largest['selected'][key]
        per_ratio[key] = {
            'delta_o10': (
                selected['dense_overlap_at_10']
                - initial['dense_overlap_at_10']
            ),
            'delta_o100': (
                selected['dense_overlap_at_100']
                - initial['dense_overlap_at_100']
            ),
            'delta_o256': (
                selected['dense_overlap_at_256']
                - initial['dense_overlap_at_256']
            ),
            'read_delta': (
                selected['posting_read_ratio']
                - initial['posting_read_ratio']
            ),
            'initial_budget_fill': (
                initial['posting_read_ratio'] / ratio
            ),
            'selected_budget_fill': (
                selected['posting_read_ratio'] / ratio
            ),
        }
    matched_gain = all(
        row['delta_o10'] >= -0.001
        and row['delta_o100'] >= 0.01
        and row['delta_o256'] >= 0.005
        and abs(row['read_delta']) <= 0.005
        and row['initial_budget_fill'] >= 0.90
        and row['selected_budget_fill'] >= 0.90
        for row in per_ratio.values()
    )
    gate = {
        'largest_beam': max(beams),
        'per_ratio': per_ratio,
        'matched_budget_material_gain': matched_gain,
    }
    decision = (
        'authorize_exact_seed_replication'
        if matched_gain
        else 'stop_or_repair_hierarchical_path_source'
    )
    summary = {
        'schema': SCHEMA,
        'decision': decision,
        'config': {
            'beams': beams,
            'read_ratios': ratios,
            'validation_cache': str(args.validation_cache),
            'initial_checkpoint': str(args.initial_checkpoint),
            'selected_checkpoint': str(args.selected_checkpoint),
        },
        'replay': replay,
        'gate': gate,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(summary),
        encoding='utf-8',
    )
    print(json.dumps({'decision': decision, 'gate': gate}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
