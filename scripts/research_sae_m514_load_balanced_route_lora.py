#!/usr/bin/env python3
"""M514 load-balanced route LoRA objective.

M513 showed that simple scalar pressure over sampled negatives narrows fanout
by removing useful candidates.  M514 keeps the same no-BM25/no-qrels setup but
adds a differentiable coordinate-load objective in the route phase:

    preserve positive soft overlap, suppress negative soft overlap,
    discourage globally overloaded document coordinates.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
import research_sae_m511_lora_route_gate as m511
import research_sae_m512_route_fanout_lora as m512
import research_sae_m513_route_objective_grid as m513
from research_sae_m393_mteb_tail_bm25_eval import write_json


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m514-load-balanced-route-lora')
DEFAULT_JSON_NAME = 'm514_load_balanced_route_lora.json'
DEFAULT_REPORT_NAME = 'm514_load_balanced_route_lora.md'


@dataclass(frozen=True)
class LoadPreset:
    name: str
    anchor_weight: float
    bce_weight: float
    listwise_weight: float
    load_balance_weight: float
    negative_k: int
    negative_overlap_weight: float
    negative_weight: float
    positive_k: int
    positive_overlap_weight: float
    route_epochs: int
    soft_temperature: float


PRESETS: dict[str, LoadPreset] = {
    'baseline': LoadPreset(
        name='baseline',
        anchor_weight=0.25,
        bce_weight=0.5,
        listwise_weight=1.0,
        load_balance_weight=0.0,
        negative_k=24,
        negative_overlap_weight=0.0,
        negative_weight=0.2,
        positive_k=8,
        positive_overlap_weight=0.0,
        route_epochs=1,
        soft_temperature=0.05,
    ),
    'load_light': LoadPreset(
        name='load_light',
        anchor_weight=0.25,
        bce_weight=0.5,
        listwise_weight=1.0,
        load_balance_weight=0.03,
        negative_k=24,
        negative_overlap_weight=0.03,
        negative_weight=0.15,
        positive_k=8,
        positive_overlap_weight=0.03,
        route_epochs=1,
        soft_temperature=0.05,
    ),
    'load_medium': LoadPreset(
        name='load_medium',
        anchor_weight=0.35,
        bce_weight=0.5,
        listwise_weight=1.0,
        load_balance_weight=0.08,
        negative_k=24,
        negative_overlap_weight=0.06,
        negative_weight=0.12,
        positive_k=8,
        positive_overlap_weight=0.06,
        route_epochs=1,
        soft_temperature=0.05,
    ),
    'load_preserve': LoadPreset(
        name='load_preserve',
        anchor_weight=0.5,
        bce_weight=0.55,
        listwise_weight=1.0,
        load_balance_weight=0.04,
        negative_k=24,
        negative_overlap_weight=0.04,
        negative_weight=0.08,
        positive_k=16,
        positive_overlap_weight=0.10,
        route_epochs=1,
        soft_temperature=0.05,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--load-presets',
        default='baseline,load_light,load_medium,load_preserve',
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
    args.load_presets = [
        item.strip()
        for item in grid_args.load_presets.split(',')
        if item.strip()
    ]
    unknown = [item for item in args.load_presets if item not in PRESETS]
    if unknown:
        raise ValueError(f'unknown load presets: {unknown}')
    return args


def log(message: str) -> None:
    print(f'[m514] {message}', flush=True)


def args_for_preset(
    args: argparse.Namespace,
    preset: LoadPreset,
) -> argparse.Namespace:
    scoped = copy.copy(args)
    scoped.route_anchor_weight = preset.anchor_weight
    scoped.route_bce_weight = preset.bce_weight
    scoped.route_listwise_weight = preset.listwise_weight
    scoped.route_negative_k = preset.negative_k
    scoped.route_negative_weight = preset.negative_weight
    scoped.route_positive_k = preset.positive_k
    scoped.route_train_epochs = preset.route_epochs
    scoped.route_load_balance_weight = preset.load_balance_weight
    scoped.route_negative_overlap_weight = preset.negative_overlap_weight
    scoped.route_positive_overlap_weight = preset.positive_overlap_weight
    scoped.route_soft_temperature = preset.soft_temperature
    return scoped


def soft_coordinate_prob(
    values: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    return F.softmax(values.abs() / max(temperature, 1.0e-6), dim=1)


def coordinate_overlap_losses(
    *,
    doc_support: torch.Tensor,
    labels: torch.Tensor,
    query_support: torch.Tensor,
    temperature: float,
) -> dict[str, torch.Tensor]:
    doc_prob = soft_coordinate_prob(doc_support, temperature=temperature)
    query_prob = soft_coordinate_prob(query_support, temperature=temperature)
    overlaps = doc_prob @ query_prob[0]
    pos_mask = labels > 0.5
    neg_mask = ~pos_mask
    positive_overlap = (
        -torch.log(overlaps[pos_mask].mean().clamp_min(1.0e-8))
        if bool(pos_mask.any())
        else torch.zeros((), dtype=torch.float32, device=doc_support.device)
    )
    negative_overlap = (
        overlaps[neg_mask].mean()
        if bool(neg_mask.any())
        else torch.zeros((), dtype=torch.float32, device=doc_support.device)
    )
    load = doc_prob.mean(dim=0)
    dims = float(load.shape[0])
    load_balance = dims * torch.sum(load * load) - 1.0
    return {
        'load_balance': load_balance,
        'negative_overlap': negative_overlap,
        'positive_overlap': positive_overlap,
    }


def train_load_balanced_route_phase(
    *,
    args: argparse.Namespace,
    groups: Sequence[m512.RouteGroup],
    model: m509.PplxDirectPostingEncoder,
    targets: Sequence[m509.DirectTaskTargets],
    tokenizer: Any,
) -> dict[str, Any]:
    if not groups or args.route_train_epochs <= 0:
        return {'groups': len(groups), 'route_train_epochs': 0}
    device = m509.resolve_device(args.device)
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        m509.optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )
    traces: dict[str, list[float]] = {
        'anchor': [],
        'bce': [],
        'listwise': [],
        'load_balance': [],
        'loss': [],
        'negative': [],
        'negative_overlap': [],
        'positive_overlap': [],
    }
    rng = np.random.default_rng(args.seed + 514)
    for epoch in range(args.route_train_epochs):
        order = np.arange(len(groups), dtype=np.int64)
        rng.shuffle(order)
        values: dict[str, list[float]] = {key: [] for key in traces}
        for group_index in order.tolist():
            group = groups[int(group_index)]
            target = targets[group.task_index]
            query_text = target.query_texts[group.query_index]
            doc_texts = [
                target.doc_texts[int(index)]
                for index in group.doc_indices.tolist()
            ]
            query_input_ids, query_attention_mask = m512.encode_texts(
                args=args,
                query=True,
                texts=[query_text],
                tokenizer=tokenizer,
            )
            doc_input_ids, doc_attention_mask = m512.encode_texts(
                args=args,
                query=False,
                texts=doc_texts,
                tokenizer=tokenizer,
            )
            query_input_ids = query_input_ids.to(device)
            query_attention_mask = query_attention_mask.to(device)
            doc_input_ids = doc_input_ids.to(device)
            doc_attention_mask = doc_attention_mask.to(device)
            query_dense, query_support = model(
                input_ids=query_input_ids,
                attention_mask=query_attention_mask,
            )
            doc_dense, doc_support = model(
                input_ids=doc_input_ids,
                attention_mask=doc_attention_mask,
            )
            query_norm = F.normalize(query_support, dim=1, eps=1.0e-12)
            doc_norm = F.normalize(doc_support, dim=1, eps=1.0e-12)
            scores = (doc_norm @ query_norm[0]) / max(
                args.route_temperature,
                1.0e-6,
            )
            labels = torch.tensor(group.labels, dtype=torch.float32, device=device)
            bce = F.binary_cross_entropy_with_logits(scores, labels)
            pos_mask = labels > 0.5
            listwise = -(
                torch.logsumexp(scores[pos_mask], dim=0)
                - torch.logsumexp(scores, dim=0)
            )
            neg_scores = scores[~pos_mask]
            negative = (
                torch.sigmoid(neg_scores).mean()
                if len(neg_scores) > 0
                else torch.zeros((), dtype=torch.float32, device=device)
            )
            dense_pred = torch.cat([query_dense, doc_dense], dim=0)
            support_pred = torch.cat([query_support, doc_support], dim=0)
            dense_target = np.vstack([
                target.query_dense[group.query_index][None, :],
                target.doc_dense[group.doc_indices],
            ])
            support_target = np.vstack([
                target.query_support[group.query_index][None, :],
                target.doc_support[group.doc_indices],
            ])
            anchor = m512.direct_anchor_loss(
                dense_pred=dense_pred,
                support_pred=support_pred,
                dense_target=dense_target,
                support_target=support_target,
                args=args,
                device=device,
            )
            overlap_losses = coordinate_overlap_losses(
                doc_support=doc_support,
                labels=labels,
                query_support=query_support,
                temperature=args.route_soft_temperature,
            )
            loss = (
                args.route_bce_weight * bce
                + args.route_listwise_weight * listwise
                + args.route_negative_weight * negative
                + args.route_anchor_weight * anchor
                + args.route_positive_overlap_weight
                * overlap_losses['positive_overlap']
                + args.route_negative_overlap_weight
                * overlap_losses['negative_overlap']
                + args.route_load_balance_weight
                * overlap_losses['load_balance']
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            values['anchor'].append(float(anchor.detach().cpu()))
            values['bce'].append(float(bce.detach().cpu()))
            values['listwise'].append(float(listwise.detach().cpu()))
            values['load_balance'].append(
                float(overlap_losses['load_balance'].detach().cpu()),
            )
            values['loss'].append(float(loss.detach().cpu()))
            values['negative'].append(float(negative.detach().cpu()))
            values['negative_overlap'].append(
                float(overlap_losses['negative_overlap'].detach().cpu()),
            )
            values['positive_overlap'].append(
                float(overlap_losses['positive_overlap'].detach().cpu()),
            )
        for key, row_values in values.items():
            traces[key].append(round(float(np.mean(row_values)), 8))
        log(
            f'route epoch {epoch + 1}/{args.route_train_epochs}: '
            f"loss={traces['loss'][-1]:.6f} "
            f"load={traces['load_balance'][-1]:.6f} "
            f"pos={traces['positive_overlap'][-1]:.6f} "
            f"neg_ov={traces['negative_overlap'][-1]:.6f}",
        )
    model.eval()
    model.cpu()
    return {
        'groups': len(groups),
        'load_balance_weight': args.route_load_balance_weight,
        'negative_k': args.route_negative_k,
        'negative_overlap_weight': args.route_negative_overlap_weight,
        'positive_k': args.route_positive_k,
        'positive_overlap_weight': args.route_positive_overlap_weight,
        'route_train_epochs': args.route_train_epochs,
        'soft_temperature': args.route_soft_temperature,
        'temperature': args.route_temperature,
        **{f'{key}_trace': value for key, value in traces.items()},
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M514 Load-Balanced Route LoRA',
        '',
        'M514 adds soft coordinate-overlap and document coordinate-load losses',
        'to the M512 route phase.  Training still uses only text, dense teacher',
        'neighbours, and sampled corpus negatives; no BM25 or qrels are used in',
        'training.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Presets: `{', '.join(payload['config']['load_presets'])}`",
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
        '| Preset | Pos K | Neg K | Load W | Pos W | NegOv W | Loss | Load |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ])
    for preset in payload['presets']:
        route = preset['route_training']
        config = preset['config']
        lines.append(
            f"| `{preset['name']}` | "
            f"{int(route['positive_k'])} | "
            f"{int(route['negative_k'])} | "
            f"{float(config['load_balance_weight']):.3f} | "
            f"{float(config['positive_overlap_weight']):.3f} | "
            f"{float(config['negative_overlap_weight']):.3f} | "
            f"`{route.get('loss_trace', [])}` | "
            f"`{route.get('load_balance_trace', [])}` |",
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
    base_state = m513.trainable_state(model)
    preset_payloads = []
    for preset_name in args.load_presets:
        preset = PRESETS[preset_name]
        scoped = args_for_preset(args, preset)
        log(f'run preset {preset.name}')
        m513.restore_trainable_state(model, base_state)
        groups = m512.collect_route_groups(targets, args=scoped)
        route_training = train_load_balanced_route_phase(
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
        })
    payload = {
        'base_training': base_training,
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'load_presets': args.load_presets,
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
