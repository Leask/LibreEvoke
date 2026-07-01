#!/usr/bin/env python3
"""M414 dense-geometry distillation.

M414 keeps training purely on materialized dense teacher vectors, but changes
the loss from pointwise vector regression to geometry preservation.  Qrels,
posting, and BM25 remain evaluation-only.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import research_sae_m412_trainable_student_dense_distill as m412
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    summarize,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import parse_csv
from research_sae_m404_multitask_dense_preservation import resolve_task_roots


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m414-geometry-dense-distill')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_STUDENT_MODEL = 'BAAI/bge-base-en-v1.5'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M414 dense-geometry student distillation.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--student-model', default=DEFAULT_STUDENT_MODEL)
    parser.add_argument('--student-query-prefix', default='')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-batch-size', type=int, default=32)
    parser.add_argument('--project-batch-size', type=int, default=128)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--query-repeat', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--checkpoint-every-epochs', type=int, default=4)
    parser.add_argument('--head-hidden-dims', default='2048')
    parser.add_argument('--dropout', type=float, default=0.02)
    parser.add_argument('--learning-rate', type=float, default=8.0e-6)
    parser.add_argument('--head-learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--train-last-layers', type=int, default=4)
    parser.add_argument('--cosine-weight', type=float, default=1.0)
    parser.add_argument('--mse-weight', type=float, default=1.0)
    parser.add_argument('--relational-kl-weight', type=float, default=0.10)
    parser.add_argument('--relational-mse-weight', type=float, default=5.0)
    parser.add_argument('--topk-sim-weight', type=float, default=5.0)
    parser.add_argument('--relational-temperature', type=float, default=0.05)
    parser.add_argument('--relational-top-k', type=int, default=8)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--eval-rows', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=414)
    parser.add_argument('--report-name', default='m414_geometry_dense.md')
    parser.add_argument('--json-name', default='m414_geometry_dense.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m414] {message}', flush=True)


def train_student(
    *,
    doc_texts: Sequence[str],
    query_texts: Sequence[str],
    doc_targets: np.ndarray,
    query_targets: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> tuple[m412.TrainableDenseStudent, Any, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = m412.resolve_torch_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model)
    base_model = AutoModel.from_pretrained(args.student_model)
    m412.configure_trainable_layers(base_model, args.train_last_layers)
    model = m412.TrainableDenseStudent(
        base_model=base_model,
        dropout=args.dropout,
        head_hidden_dims=m412.parse_int_csv(args.head_hidden_dims),
        output_dims=doc_targets.shape[1],
    ).to(device)
    rows = build_geometry_training_rows(
        doc_texts=doc_texts,
        query_texts=query_texts,
        doc_targets=doc_targets,
        query_targets=query_targets,
        max_rows=args.max_train_rows,
        query_repeat=args.query_repeat,
        rng=rng,
    )
    loader = DataLoader(
        m412.TextDenseDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: m412.collate_rows(
            batch,
            tokenizer=tokenizer,
            args=args,
        ),
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        m412.build_optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )
    traces: dict[str, list[float]] = {
        'cosine': [],
        'loss': [],
        'mse': [],
        'relational_kl': [],
        'relational_mse': [],
        'topk_sim': [],
    }
    model.train()
    for epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for batch in loader:
            input_ids, attention_mask, targets = m412.move_batch(batch, device)
            predicted = model(input_ids=input_ids, attention_mask=attention_mask)
            losses = geometry_losses(predicted=predicted, targets=targets, args=args)
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key in traces:
                epoch_values[key].append(float(losses[key].detach().cpu()))
        for key, values_for_key in epoch_values.items():
            traces[key].append(round(float(np.mean(values_for_key)), 8))
        log(
            'epoch '
            f'{epoch + 1}/{args.epochs}: '
            f"loss={traces['loss'][-1]:.6f} "
            f"cos={traces['cosine'][-1]:.6f} "
            f"relkl={traces['relational_kl'][-1]:.6f} "
            f"relmse={traces['relational_mse'][-1]:.6f} "
            f"topk={traces['topk_sim'][-1]:.6f}",
        )
        if (
            args.checkpoint_every_epochs > 0
            and (epoch + 1) % args.checkpoint_every_epochs == 0
        ):
            m412.save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                args=args,
            )
    model.cpu()
    model.eval()
    return model, tokenizer, {
        'checkpoint_every_epochs': args.checkpoint_every_epochs,
        'device': str(device),
        'epochs': args.epochs,
        'head_hidden_dims': m412.parse_int_csv(args.head_hidden_dims),
        'loss_weights': {
            'cosine': args.cosine_weight,
            'mse': args.mse_weight,
            'relational_kl': args.relational_kl_weight,
            'relational_mse': args.relational_mse_weight,
            'topk_sim': args.topk_sim_weight,
        },
        'max_train_rows': args.max_train_rows,
        'query_repeat': args.query_repeat,
        'relational_temperature': args.relational_temperature,
        'relational_top_k': args.relational_top_k,
        'rows': len(rows),
        'train_last_layers': args.train_last_layers,
        'trainable_parameters': m412.count_trainable_parameters(model),
        'variant': 'geometry_dense_distill',
        **{f'{key}_trace': values for key, values in traces.items()},
    }


def build_geometry_training_rows(
    *,
    doc_texts: Sequence[str],
    query_texts: Sequence[str],
    doc_targets: np.ndarray,
    query_targets: np.ndarray,
    max_rows: int,
    query_repeat: int,
    rng: np.random.Generator,
) -> list[m412.TextDenseRow]:
    rows = m412.build_training_rows(
        doc_texts=doc_texts,
        query_texts=query_texts,
        doc_targets=doc_targets,
        query_targets=query_targets,
        max_rows=max_rows,
        rng=rng,
    )
    if query_repeat <= 1:
        return rows
    query_rows = [row for row in rows if row.query]
    for _ in range(query_repeat - 1):
        rows.extend(query_rows)
    return rows


def geometry_losses(
    *,
    predicted: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    cosine_loss = 1.0 - torch.sum(predicted * targets, dim=1).mean()
    mse_loss = F.mse_loss(predicted, targets)
    rel_kl, rel_mse, topk_sim = relational_losses(
        predicted=predicted,
        targets=targets,
        temperature=args.relational_temperature,
        top_k=args.relational_top_k,
    )
    loss = (
        args.cosine_weight * cosine_loss
        + args.mse_weight * mse_loss
        + args.relational_kl_weight * rel_kl
        + args.relational_mse_weight * rel_mse
        + args.topk_sim_weight * topk_sim
    )
    return {
        'cosine': cosine_loss,
        'loss': loss,
        'mse': mse_loss,
        'relational_kl': rel_kl,
        'relational_mse': rel_mse,
        'topk_sim': topk_sim,
    }


def relational_losses(
    *,
    predicted: torch.Tensor,
    targets: torch.Tensor,
    temperature: float,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = predicted.shape[0]
    if batch_size <= 1:
        zero = predicted.sum() * 0.0
        return zero, zero, zero
    pred_sim = predicted @ predicted.T
    target_sim = targets @ targets.T
    eye = torch.eye(batch_size, dtype=torch.bool, device=predicted.device)
    pred_neighbors = pred_sim.masked_fill(eye, -1.0e4)
    target_neighbors = target_sim.masked_fill(eye, -1.0e4)
    safe_temperature = max(float(temperature), 1.0e-6)
    teacher_probs = F.softmax(target_neighbors / safe_temperature, dim=1)
    student_log_probs = F.log_softmax(
        pred_neighbors / safe_temperature,
        dim=1,
    )
    rel_kl = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction='batchmean',
    ) * (safe_temperature ** 2)
    rel_mse = F.mse_loss(pred_sim[~eye], target_sim[~eye])
    k = min(int(top_k), batch_size - 1)
    if k <= 0:
        topk_sim = pred_sim.sum() * 0.0
    else:
        indices = target_neighbors.topk(k, dim=1).indices
        topk_sim = F.mse_loss(
            pred_sim.gather(1, indices),
            target_sim.gather(1, indices),
        )
    return rel_kl, rel_mse, topk_sim


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    config = payload['config']
    lines = [
        '# M414 Geometry Dense Distillation',
        '',
        'M414 trains a raw-text student encoder against materialized dense',
        'teacher vectors using geometry-preserving losses.  Qrels, posting,',
        'and BM25 are evaluation-only.',
        '',
        '## Config',
        '',
        f"- Shared root: `{config['shared_root']}`",
        f"- Tasks: `{', '.join(config['tasks'])}`",
        f"- Student model: `{config['student_model']}`",
        f"- Max train rows: `{config['max_train_rows']}`",
        f"- Query repeat: `{config['query_repeat']}`",
        f"- Epochs: `{config['epochs']}`",
        f"- Train last layers: `{config['train_last_layers']}`",
        f"- Loss weights: `{config['loss_weights']}`",
        '',
        '## Macro Mean',
        '',
        '| Source | NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['main_score']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {float(row['main_score']):.5f} | "
            f"{int(row['tasks'])} |",
        )
    lines.extend([
        '',
        '## Representation Diagnostics',
        '',
        '| Task | Doc Dense Cos | Query Dense Cos | Doc Active Jaccard | Query Active Jaccard |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']['trainable_student_dense']['representation']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_dense_cosine']):.5f} | "
            f"{float(row['query_dense_cosine']):.5f} | "
            f"{float(row['doc_active_jaccard']):.5f} | "
            f"{float(row['query_active_jaccard']):.5f} |",
        )
    lines.extend([
        '',
        '## Training Diagnostics',
        '',
    ])
    for unit in payload['units']:
        training = unit['diagnostics']['trainable_student_dense']['training']
        lines.append(f"### `{unit['task']}`")
        lines.append(f"- Final loss: `{training['loss_trace'][-1]:.6f}`")
        lines.append(f"- Final cosine loss: `{training['cosine_trace'][-1]:.6f}`")
        lines.append(
            f"- Final relational KL: `{training['relational_kl_trace'][-1]:.6f}`",
        )
        lines.append(
            f"- Final relational MSE: `{training['relational_mse_trace'][-1]:.6f}`",
        )
        lines.append(f"- Final top-k sim MSE: `{training['topk_sim_trace'][-1]:.6f}`")
        lines.append('')
    lines.extend([
        '## Unit Rows',
        '',
        '| Task | Source | NDCG@10 | Touch | Dense O@100 | Recall@100 | MRR@20 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        fanout = row.get('fanout', {})
        overlap = row.get('teacher_overlap', {})
        metrics = row.get('metrics', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{float(row['main_score']):.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(overlap.get('overlap_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
            f"{float(metrics.get('map_at_100', 0.0)):.5f} |",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    m412.log = log
    m412.train_student = train_student
    task_roots = resolve_task_roots(
        parse_csv(args.tasks),
        shared_root=args.shared_root,
    )
    units = [m412.run_task(task_root, args=args) for _name, task_root in task_roots]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get(
                        'teacher_overlap',
                        {},
                    )
                    break
    payload = {
        'config': {
            'device': args.device,
            'epochs': args.epochs,
            'checkpoint_every_epochs': args.checkpoint_every_epochs,
            'head_hidden_dims': args.head_hidden_dims,
            'loss_weights': {
                'cosine': args.cosine_weight,
                'mse': args.mse_weight,
                'relational_kl': args.relational_kl_weight,
                'relational_mse': args.relational_mse_weight,
                'topk_sim': args.topk_sim_weight,
            },
            'max_train_rows': args.max_train_rows,
            'query_repeat': args.query_repeat,
            'relational_temperature': args.relational_temperature,
            'relational_top_k': args.relational_top_k,
            'shared_root': str(args.shared_root),
            'student_model': args.student_model,
            'student_query_prefix': args.student_query_prefix,
            'tasks': [name for name, _root in task_roots],
            'train_last_layers': args.train_last_layers,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
