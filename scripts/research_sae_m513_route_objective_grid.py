#!/usr/bin/env python3
"""M513 route objective balance grid.

M512 showed that route-aware training can reduce posting fanout while keeping
qrels quality, but candidate recall became the bottleneck.  M513 trains the
same base PPLX-LoRA model once, then reloads the base trainable weights for a
small grid of route-objective settings.

The grid still uses no BM25 and no qrels in training.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
import research_sae_m511_lora_route_gate as m511
import research_sae_m512_route_fanout_lora as m512
from research_sae_m393_mteb_tail_bm25_eval import write_json


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m513-route-objective-grid')
DEFAULT_JSON_NAME = 'm513_route_objective_grid.json'
DEFAULT_REPORT_NAME = 'm513_route_objective_grid.md'


@dataclass(frozen=True)
class GridPreset:
    name: str
    anchor_weight: float
    bce_weight: float
    negative_k: int
    negative_weight: float
    positive_k: int
    route_epochs: int


PRESETS: dict[str, GridPreset] = {
    'baseline': GridPreset(
        name='baseline',
        anchor_weight=0.25,
        bce_weight=0.5,
        negative_k=24,
        negative_weight=0.2,
        positive_k=8,
        route_epochs=1,
    ),
    'preserve16': GridPreset(
        name='preserve16',
        anchor_weight=0.5,
        bce_weight=0.6,
        negative_k=24,
        negative_weight=0.1,
        positive_k=16,
        route_epochs=1,
    ),
    'preserve16_neg48_e2': GridPreset(
        name='preserve16_neg48_e2',
        anchor_weight=0.5,
        bce_weight=0.6,
        negative_k=48,
        negative_weight=0.1,
        positive_k=16,
        route_epochs=2,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--grid-presets',
        default='baseline,preserve16,preserve16_neg48_e2',
    )
    grid_args, remaining = parser.parse_known_args()

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *remaining]
        args = m512.parse_args()
    finally:
        sys.argv = old_argv

    args.output_root = (
        DEFAULT_OUTPUT_ROOT
        if args.output_root == m512.DEFAULT_OUTPUT_ROOT
        else args.output_root
    )
    args.json_name = (
        DEFAULT_JSON_NAME
        if args.json_name == m512.DEFAULT_JSON_NAME
        else args.json_name
    )
    args.report_name = (
        DEFAULT_REPORT_NAME
        if args.report_name == m512.DEFAULT_REPORT_NAME
        else args.report_name
    )
    args.grid_presets = [
        item.strip()
        for item in grid_args.grid_presets.split(',')
        if item.strip()
    ]
    unknown = [item for item in args.grid_presets if item not in PRESETS]
    if unknown:
        raise ValueError(f'unknown grid presets: {unknown}')
    return args


def log(message: str) -> None:
    print(f'[m513] {message}', flush=True)


def trainable_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def restore_trainable_state(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name not in state:
                continue
            parameter.copy_(state[name].to(device=parameter.device))


def args_for_preset(
    args: argparse.Namespace,
    preset: GridPreset,
) -> argparse.Namespace:
    scoped = copy.copy(args)
    scoped.route_anchor_weight = preset.anchor_weight
    scoped.route_bce_weight = preset.bce_weight
    scoped.route_negative_k = preset.negative_k
    scoped.route_negative_weight = preset.negative_weight
    scoped.route_positive_k = preset.positive_k
    scoped.route_train_epochs = preset.route_epochs
    return scoped


def macro_row(payload: dict[str, Any], source: str) -> dict[str, Any]:
    return payload['summary']['source_macro'][source]


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M513 Route Objective Grid',
        '',
        'M513 trains one base PPLX-LoRA model, then sweeps route objective',
        'weights to recover candidate recall while keeping M512 fanout gains.',
        'No BM25 or qrels are used in training.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Presets: `{', '.join(payload['config']['grid_presets'])}`",
        f"- Route prefixes: `{payload['config']['route_prefixes']}`",
        f"- Route doc limit: `{payload['config']['route_doc_limit']}`",
        '',
        '## Preset Macro',
        '',
        '| Preset | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Cand R@100 | Touch |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for preset in payload['presets']:
        for source, row in sorted(
            preset['summary']['source_macro'].items(),
            key=lambda item: (
                0 if item[0].startswith('m511_lora_support') else 1,
                item[0],
            ),
        ):
            if not source.startswith('m511_lora_support'):
                continue
            lines.append(
                f"| `{preset['name']}` | `{source}` | "
                f"{float(row['ndcg_at_10']):.5f} | "
                f"{float(row['recall_at_100']):.5f} | "
                f"{float(row['mrr_at_20']):.5f} | "
                f"{float(row['map_at_100']):.5f} | "
                f"{float(row['candidate_recall_at_100']):.5f} | "
                f"{float(row['touched_ratio']):.5f} |",
            )
    lines.extend([
        '',
        '## Route Training',
        '',
        '| Preset | Pos K | Neg K | Epochs | Neg Weight | Anchor | Loss Trace |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for preset in payload['presets']:
        route = preset['route_training']
        lines.append(
            f"| `{preset['name']}` | "
            f"{int(route['positive_k'])} | "
            f"{int(route['negative_k'])} | "
            f"{int(route['route_train_epochs'])} | "
            f"{float(preset['config']['negative_weight']):.3f} | "
            f"{float(preset['config']['anchor_weight']):.3f} | "
            f"`{route.get('loss_trace', [])}` |",
        )
    lines.extend([
        '',
        '## Base Training',
        '',
        f"`{payload['base_training']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = m509.m508.resolve_task_roots(args.tasks, shared_root=args.shared_root)
    targets = [
        m509.build_direct_targets(task, root, index, args=args)
        for index, (task, root) in enumerate(task_roots)
    ]
    rows = m509.build_training_rows(targets, args=args)
    if not rows:
        raise ValueError('no training rows collected')
    dense_dims = int(targets[0].doc_dense.shape[1])
    log(f'train base LoRA rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, base_training = m510.train_model(
        rows,
        args=args,
        dense_dims=dense_dims,
    )
    base_state = trainable_state(model)
    preset_payloads = []
    for preset_name in args.grid_presets:
        preset = PRESETS[preset_name]
        scoped = args_for_preset(args, preset)
        log(f'run preset {preset.name}')
        restore_trainable_state(model, base_state)
        groups = m512.collect_route_groups(targets, args=scoped)
        route_training = m512.train_route_phase(
            args=scoped,
            groups=groups,
            model=model,
            targets=targets,
            tokenizer=tokenizer,
        )
        units = [
            m511.evaluate_route_task(
                task,
                root,
                task_index=index,
                target=targets[index],
                model=model,
                tokenizer=tokenizer,
                args=scoped,
            )
            for index, (task, root) in enumerate(task_roots)
        ]
        preset_payloads.append({
            'config': {
                'anchor_weight': preset.anchor_weight,
                'bce_weight': preset.bce_weight,
                'negative_k': preset.negative_k,
                'negative_weight': preset.negative_weight,
                'positive_k': preset.positive_k,
                'route_epochs': preset.route_epochs,
            },
            'name': preset.name,
            'route_training': route_training,
            'summary': m511.summarize_payload(units),
            'units': units,
        })
    payload = {
        'base_training': base_training,
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'grid_presets': args.grid_presets,
            'model_name': args.model_name,
            'route_doc_limit': args.route_doc_limit,
            'route_prefixes': m511.m506.parse_csv(args.route_prefixes),
            'route_teacher_docs_per_query': args.route_teacher_docs_per_query,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'presets': preset_payloads,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print({
        preset['name']: preset['summary']['source_macro']
        for preset in preset_payloads
    })
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
