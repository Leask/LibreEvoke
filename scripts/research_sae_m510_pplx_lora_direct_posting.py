#!/usr/bin/env python3
"""M510 PPLX LoRA direct posting smoke.

M509 validated the raw PPLX -> dense/support-head pipeline, but head-only and
one-layer transfer did not learn the posting support shape reliably.  M510
adds a small internal LoRA wrapper to the last transformer blocks while keeping
the same M508 direct-posting target and no-BM25/no-qrels first-stage loss.

This script intentionally does not depend on PEFT.  It avoids changing the
remote torch stack and keeps the experiment self-contained.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import torch
from torch import nn

import research_sae_m509_pplx_direct_posting_encoder as m509
from research_sae_m393_mteb_tail_bm25_eval import write_json


LORA_TARGET_SUFFIXES = (
    'q_proj',
    'k_proj',
    'v_proj',
    'o_proj',
    'gate_proj',
    'up_proj',
    'down_proj',
)


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        *,
        alpha: float,
        dropout: float,
        rank: int,
    ) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scaling = float(alpha) / float(max(1, rank))
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.base(values) + self.lora_b(self.lora_a(self.dropout(values))) * self.scaling


def parse_args() -> argparse.Namespace:
    args = m509.parse_args()
    # Reuse M509's train_last_layers as the LoRA attachment depth.  This keeps
    # command lines comparable with M509 while changing only the adaptation
    # mechanism from full-layer unfreeze to low-rank adapters.
    if args.train_last_layers <= 0:
        args.train_last_layers = 2
    args.lora_rank = 8
    args.lora_alpha = 16.0
    args.lora_dropout = 0.05
    args.json_name = (
        'm510_pplx_lora_direct_posting.json'
        if args.json_name == 'm509_pplx_direct_posting.json'
        else args.json_name
    )
    args.report_name = (
        'm510_pplx_lora_direct_posting.md'
        if args.report_name == 'm509_pplx_direct_posting.md'
        else args.report_name
    )
    return args


def log(message: str) -> None:
    print(f'[m510] {message}', flush=True)


def linear_parent(root: nn.Module, path: str) -> tuple[nn.Module, str]:
    parts = path.split('.')
    parent: nn.Module = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def layer_modules(base_model: Any) -> list[nn.Module]:
    layers = m509.layer_candidates(base_model)
    if not layers:
        raise ValueError('could not find transformer layers for LoRA')
    return layers


def install_lora(
    base_model: Any,
    *,
    alpha: float,
    dropout: float,
    layers: int,
    rank: int,
) -> list[str]:
    for parameter in base_model.parameters():
        parameter.requires_grad = False
    transformer_layers = layer_modules(base_model)
    selected = transformer_layers[-layers:]
    installed = []
    for layer_offset, layer in enumerate(selected, start=len(transformer_layers) - layers):
        for name, module in list(layer.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            if not name.endswith(LORA_TARGET_SUFFIXES):
                continue
            parent, child = linear_parent(layer, name)
            setattr(
                parent,
                child,
                LoRALinear(
                    module,
                    alpha=alpha,
                    dropout=dropout,
                    rank=rank,
                ),
            )
            installed.append(f'layer{layer_offset}.{name}')
    if not installed:
        raise ValueError('no LoRA modules installed')
    return installed


def build_lora_model(
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[m509.PplxDirectPostingEncoder, Any, list[str]]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        **m509.tokenizer_load_kwargs(args),
    )
    load_kwargs = m509.model_load_kwargs(args)
    try:
        base_model = AutoModel.from_pretrained(
            args.model_name,
            attn_implementation='eager',
            **load_kwargs,
        )
    except TypeError:
        base_model = AutoModel.from_pretrained(args.model_name, **load_kwargs)
    installed = install_lora(
        base_model,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        layers=args.train_last_layers,
        rank=args.lora_rank,
    )
    model = m509.PplxDirectPostingEncoder(
        base_model=base_model,
        dense_dims=dense_dims,
        dropout=args.dropout,
        support_hidden_dims=args.support_hidden_dims,
    )
    return model, tokenizer, installed


def train_model(
    rows: list[m509.DirectPostingRow],
    *,
    args: argparse.Namespace,
    dense_dims: int,
) -> tuple[m509.PplxDirectPostingEncoder, Any, dict[str, Any]]:
    torch.manual_seed(args.seed)
    device = m509.resolve_device(args.device)
    model, tokenizer, installed = build_lora_model(args, dense_dims)
    model.to(device)
    loader = torch.utils.data.DataLoader(
        m509.DirectPostingDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: m509.collate_rows(batch, tokenizer=tokenizer, args=args),
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(
        m509.optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )
    trace_keys = [
        'active_bce',
        'active_magnitude',
        'dense_cosine',
        'dense_mse',
        'inactive',
        'loss',
        'support_cosine',
        'support_loss',
        'support_mse',
    ]
    traces: dict[str, list[float]] = {key: [] for key in trace_keys}
    model.train()
    for epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in trace_keys}
        for raw_batch in loader:
            input_ids, attention_mask, dense_target, support_target = [
                value.to(device)
                for value in raw_batch
            ]
            dense_pred, support_pred = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            losses = m509.direct_losses(
                dense_pred=dense_pred,
                support_pred=support_pred,
                dense_target=dense_target,
                support_target=support_target,
                args=args,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key in trace_keys:
                epoch_values[key].append(float(losses[key].detach().cpu()))
        for key, values_for_key in epoch_values.items():
            traces[key].append(round(float(torch.tensor(values_for_key).mean()), 8))
        log(
            f'epoch {epoch + 1}/{args.epochs}: '
            f"loss={traces['loss'][-1]:.6f} "
            f"dense={traces['dense_cosine'][-1]:.6f} "
            f"support={traces['support_loss'][-1]:.6f}",
        )
    model.eval()
    model.cpu()
    total, trainable = m509.count_parameters(model)
    return model, tokenizer, {
        'device': str(device),
        'epochs': args.epochs,
        'lora_alpha': args.lora_alpha,
        'lora_dropout': args.lora_dropout,
        'lora_layers': args.train_last_layers,
        'lora_modules': installed,
        'lora_rank': args.lora_rank,
        'rows': len(rows),
        'total_parameters': total,
        'trainable_parameters': trainable,
        'variant': 'pplx_lora_direct_posting',
        **{f'{key}_trace': value for key, value in traces.items()},
    }


def render_markdown(path: Any, payload: dict[str, Any]) -> None:
    lines = [
        '# M510 PPLX LoRA Direct Posting',
        '',
        'M510 trains internal lightweight LoRA adapters on the PPLX root while',
        'keeping the M508 direct posting target and no-BM25 first-stage loss.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Model: `{payload['config']['model_name']}`",
        f"- Model revision: `{payload['config']['model_revision']}`",
        f"- Fix Mistral regex: `{payload['config']['fix_mistral_regex']}`",
        f"- LoRA layers: `{payload['training']['lora_layers']}`",
        f"- LoRA rank: `{payload['training']['lora_rank']}`",
        f"- Trainable parameters: `{payload['training']['trainable_parameters']}`",
        '',
        '## Macro Diagnostics',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key, value in sorted(payload['summary'].items()):
        lines.append(f'| `{key}` | {float(value):.5f} |')
    lines.extend([
        '',
        '## Task Diagnostics',
        '',
        '| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | '
        'Query Support Cos | Doc Active Jaccard | Query Active Jaccard | '
        'Subset Cand R@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_dense_cosine']):.5f} | "
            f"{float(row['query_dense_cosine']):.5f} | "
            f"{float(row['doc_support_cosine']):.5f} | "
            f"{float(row['query_support_cosine']):.5f} | "
            f"{float(row['doc_support_active_jaccard']):.5f} | "
            f"{float(row['query_support_active_jaccard']):.5f} | "
            f"{float(row['subset_candidate_recall_at_100']):.5f} |",
        )
    lines.extend([
        '',
        '## LoRA Modules',
        '',
        f"`{payload['training']['lora_modules']}`",
        '',
        '## Training Trace',
        '',
        f"`{payload['training']}`",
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
    log(f'train PPLX LoRA direct posting rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, training = train_model(rows, args=args, dense_dims=dense_dims)
    units = m509.evaluate_targets(targets, model=model, tokenizer=tokenizer, args=args)
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'eval_doc_rows': args.eval_doc_rows,
            'eval_query_rows': args.eval_query_rows,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'max_query_rows_per_task': args.max_query_rows_per_task,
            'fix_mistral_regex': args.fix_mistral_regex,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'query_prefix': args.query_prefix,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
            'variant': args.variant,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': m509.summarize(units),
        'training': training,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
