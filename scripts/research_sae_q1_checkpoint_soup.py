#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Average compatible Q1 BM25-SAE checkpoints.',
    )
    parser.add_argument(
        '--member',
        action='append',
        required=True,
        help='Checkpoint member as label:weight:path.',
    )
    parser.add_argument('--output-checkpoint', type=Path, required=True)
    parser.add_argument('--output-id', required=True)
    parser.add_argument('--summary-json', type=Path)
    return parser.parse_args()


def parse_member(spec: str) -> tuple[str, float, Path]:
    parts = spec.split(':', 2)
    if len(parts) != 3:
        raise ValueError(f'--member must be label:weight:path, got {spec!r}')
    label, weight_text, path_text = parts
    if not label:
        raise ValueError(f'member label is empty in {spec!r}')
    weight = float(weight_text)
    if weight <= 0.0:
        raise ValueError(f'member weight must be positive in {spec!r}')
    return label, weight, Path(path_text)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def validate_state_dicts(
    reference_state: dict[str, torch.Tensor],
    candidate_state: dict[str, torch.Tensor],
    *,
    candidate_label: str,
) -> None:
    reference_keys = set(reference_state)
    candidate_keys = set(candidate_state)
    if reference_keys != candidate_keys:
        mismatch = sorted(reference_keys ^ candidate_keys)
        raise ValueError(
            f'checkpoint model keys differ for {candidate_label}: {mismatch[:20]}',
        )
    for key in sorted(reference_keys):
        if reference_state[key].shape != candidate_state[key].shape:
            raise ValueError(
                f'checkpoint tensor shape differs for {candidate_label}:{key}: '
                f'{tuple(reference_state[key].shape)} != '
                f'{tuple(candidate_state[key].shape)}',
            )


def build_soup_payload(
    members: list[tuple[str, float, Path, dict[str, Any]]],
    *,
    output_id: str,
) -> dict[str, Any]:
    reference_payload = members[0][3]
    reference_state = reference_payload['model']
    total_weight = sum(weight for _, weight, _, _ in members)
    normalized_members = [
        (label, weight / total_weight, path, payload)
        for label, weight, path, payload in members
    ]

    for label, _, _, payload in normalized_members[1:]:
        validate_state_dicts(reference_state, payload['model'], candidate_label=label)

    payload = copy.deepcopy(reference_payload)
    payload['model'] = {}
    for key, reference_value in reference_state.items():
        if torch.is_floating_point(reference_value):
            value = torch.zeros_like(reference_value)
            for _, normalized_weight, _, member_payload in normalized_members:
                value.add_(member_payload['model'][key], alpha=float(normalized_weight))
            payload['model'][key] = value
        else:
            payload['model'][key] = reference_value

    soup_metadata = {
        'members': [
            {
                'label': label,
                'normalized_weight': float(normalized_weight),
                'path': str(path),
            }
            for label, normalized_weight, path, _ in normalized_members
        ],
    }

    config = dict(payload.get('config') or {})
    config['checkpoint_id'] = output_id
    config['run_name'] = output_id
    config['lineage'] = (
        f"{config.get('lineage', 'Q1 BM25-SAE')} + checkpoint soup "
        f"members={len(normalized_members)}"
    )
    config['checkpoint_soup'] = soup_metadata
    payload['config'] = config

    q1_protocol = dict(payload.get('q1_protocol') or {})
    q1_protocol['checkpoint_id'] = output_id
    q1_protocol['lineage'] = config['lineage']
    q1_protocol['stage'] = 'Q1-DATA-checkpoint-soup'
    q1_protocol['experiment_stage'] = 'Q1-DATA-checkpoint-soup'
    q1_protocol['checkpoint_soup'] = soup_metadata
    payload['q1_protocol'] = q1_protocol

    payload['best_event'] = dict(payload.get('best_event') or {})
    payload['best_event']['event'] = 'checkpoint_soup'
    payload['best_event']['checkpoint_id'] = output_id
    payload['best_event']['checkpoint_soup'] = soup_metadata
    return payload


def main() -> int:
    args = parse_args()
    parsed_members = [parse_member(spec) for spec in args.member]
    if len(parsed_members) < 2:
        raise ValueError('checkpoint soup requires at least two members')

    members = []
    for label, weight, path in parsed_members:
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = torch.load(path, map_location='cpu', weights_only=False)
        members.append((label, weight, path, payload))

    payload = build_soup_payload(members, output_id=args.output_id)
    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output_checkpoint)

    summary = {
        'output_checkpoint': str(args.output_checkpoint),
        'output_id': args.output_id,
        'members': [
            {'label': label, 'path': str(path), 'weight': float(weight)}
            for label, weight, path, _ in members
        ],
        'normalized_members': payload['config']['checkpoint_soup']['members'],
    }
    if args.summary_json:
        write_json(args.summary_json, summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
