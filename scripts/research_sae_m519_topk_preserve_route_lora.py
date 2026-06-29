#!/usr/bin/env python3
"""M519 topK-preserving route LoRA canary.

M516-M518 closed the simple adaptive-prefix controller branch.  M519 moves back
to the encoder/support head: keep the M514 route loss, but expand dense-teacher
positive coverage in the route phase.

The question is whether the text encoder can retain more dense TopK candidate
support at the same p64/p96/p128 route frontier, instead of relying on a
post-hoc fanout controller.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
import research_sae_m511_lora_route_gate as m511
import research_sae_m512_route_fanout_lora as m512
import research_sae_m513_route_objective_grid as m513
import research_sae_m514_load_balanced_route_lora as m514
from research_sae_m393_mteb_tail_bm25_eval import write_json


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m519-topk-preserve-route-lora')
DEFAULT_JSON_NAME = 'm519_topk_preserve_route_lora.json'
DEFAULT_REPORT_NAME = 'm519_topk_preserve_route_lora.md'


PRESETS: dict[str, m514.LoadPreset] = {
    'baseline_pos8': m514.LoadPreset(
        name='baseline_pos8',
        anchor_weight=0.25,
        bce_weight=0.50,
        listwise_weight=1.00,
        load_balance_weight=0.0,
        negative_k=24,
        negative_overlap_weight=0.0,
        negative_weight=0.20,
        positive_k=8,
        positive_overlap_weight=0.0,
        route_epochs=1,
        soft_temperature=0.05,
    ),
    'preserve_pos32': m514.LoadPreset(
        name='preserve_pos32',
        anchor_weight=0.35,
        bce_weight=0.70,
        listwise_weight=1.00,
        load_balance_weight=0.0,
        negative_k=64,
        negative_overlap_weight=0.02,
        negative_weight=0.10,
        positive_k=32,
        positive_overlap_weight=0.05,
        route_epochs=1,
        soft_temperature=0.05,
    ),
    'preserve_pos64': m514.LoadPreset(
        name='preserve_pos64',
        anchor_weight=0.40,
        bce_weight=0.75,
        listwise_weight=1.00,
        load_balance_weight=0.0,
        negative_k=64,
        negative_overlap_weight=0.02,
        negative_weight=0.08,
        positive_k=64,
        positive_overlap_weight=0.06,
        route_epochs=1,
        soft_temperature=0.05,
    ),
    'preserve_pos32_e2': m514.LoadPreset(
        name='preserve_pos32_e2',
        anchor_weight=0.40,
        bce_weight=0.70,
        listwise_weight=1.00,
        load_balance_weight=0.0,
        negative_k=64,
        negative_overlap_weight=0.02,
        negative_weight=0.08,
        positive_k=32,
        positive_overlap_weight=0.06,
        route_epochs=2,
        soft_temperature=0.05,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--topk-preserve-presets',
        default='baseline_pos8,preserve_pos32,preserve_pos64,preserve_pos32_e2',
    )
    local_args, remaining = parser.parse_known_args()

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
    args.topk_preserve_presets = [
        item.strip()
        for item in local_args.topk_preserve_presets.split(',')
        if item.strip()
    ]
    unknown = [item for item in args.topk_preserve_presets if item not in PRESETS]
    if unknown:
        raise ValueError(f'unknown M519 presets: {unknown}')
    return args


def log(message: str) -> None:
    print(f'[m519] {message}', flush=True)


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get('metrics', {}).get(name, 0.0))


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M519 TopK-Preserve Route LoRA',
        '',
        'M519 returns to the encoder/support route objective after M516-M518',
        'rejected simple adaptive prefix controllers.  It expands dense-teacher',
        'positive coverage in the route phase and compares same-run presets.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Presets: `{', '.join(payload['config']['presets'])}`",
        f"- Route prefixes: `{payload['config']['route_prefixes']}`",
        f"- Route doc limit: `{payload['config']['route_doc_limit']}`",
        '',
        '## Preset Matrix',
        '',
        '| Preset | Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Cand R@100 | Touch |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for preset in payload['presets']:
        for source, row in sorted(preset['summary']['source_macro'].items()):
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
        '| Preset | Pos K | Neg K | Epochs | Anchor | BCE | PosOv | NegOv | Loss |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for preset in payload['presets']:
        route = preset['route_training']
        config = preset['config']
        lines.append(
            f"| `{preset['name']}` | "
            f"{int(route['positive_k'])} | "
            f"{int(route['negative_k'])} | "
            f"{int(route['route_train_epochs'])} | "
            f"{float(config['anchor_weight']):.2f} | "
            f"{float(config['bce_weight']):.2f} | "
            f"{float(config['positive_overlap_weight']):.2f} | "
            f"{float(config['negative_overlap_weight']):.2f} | "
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


def run_preset(
    *,
    args: argparse.Namespace,
    base_state: dict[str, Any],
    model: m509.PplxDirectPostingEncoder,
    preset: m514.LoadPreset,
    targets: list[m509.DirectTaskTargets],
    task_roots: list[tuple[str, Path]],
    tokenizer: Any,
) -> dict[str, Any]:
    scoped = m514.args_for_preset(args, preset)
    log(f'run preset {preset.name}')
    m513.restore_trainable_state(model, base_state)
    groups = m512.collect_route_groups(targets, args=scoped)
    route_training = m514.train_load_balanced_route_phase(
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
    return {
        'config': {
            'anchor_weight': preset.anchor_weight,
            'bce_weight': preset.bce_weight,
            'listwise_weight': preset.listwise_weight,
            'load_balance_weight': preset.load_balance_weight,
            'negative_k': preset.negative_k,
            'negative_overlap_weight': preset.negative_overlap_weight,
            'negative_weight': preset.negative_weight,
            'positive_k': preset.positive_k,
            'positive_overlap_weight': preset.positive_overlap_weight,
            'route_epochs': preset.route_epochs,
            'soft_temperature': preset.soft_temperature,
        },
        'name': preset.name,
        'route_training': route_training,
        'summary': m511.summarize_payload(units),
        'units': units,
    }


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
    base_state = m513.trainable_state(model)
    preset_payloads = [
        run_preset(
            args=args,
            base_state=base_state,
            model=model,
            preset=PRESETS[preset_name],
            targets=targets,
            task_roots=task_roots,
            tokenizer=tokenizer,
        )
        for preset_name in args.topk_preserve_presets
    ]
    payload = {
        'base_training': base_training,
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'model_name': args.model_name,
            'presets': args.topk_preserve_presets,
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
