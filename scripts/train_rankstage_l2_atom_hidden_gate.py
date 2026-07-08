#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from analyze_rankstage_l2_atom_runtime_gate import (
    DEFAULT_GATE_SCALES,
    DEFAULT_SCALES,
    METRIC,
    policy_breakdowns,
    runtime_feature_rows,
    safe_float,
    scale_key,
    scale_label,
    scale_metric_rows,
    select_gate_policy,
    split_group,
    write_json,
)
from eval_rankstage_l2_atom_transformer_reranker import load_head, resolve_scalar_ablation
from eval_rankstage_l2_frozen_atom_head import OodEvalBank, load_ood_eval_bank, root_label
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_atom_transformer_reranker import (
    AtomSlateTransformer,
    freeze_module,
    scalar_ablation_indices,
)


DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l2-s43-hidden-gate-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train an admission gate from frozen S31 atom-transformer hidden states.',
    )
    parser.add_argument('--head-checkpoint', type=Path, required=True)
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=256)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--scalar-ablation', default='bm25')
    parser.add_argument('--scale', action='append', default=[])
    parser.add_argument('--gate-scale', action='append', default=[])
    parser.add_argument('--gate-label-margin', type=float, default=0.0)
    parser.add_argument('--large-loss-weight', type=float, default=0.10)
    parser.add_argument('--negative-rate-weight', type=float, default=0.0)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=1200)
    parser.add_argument('--lr', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--seed', type=int, default=42860)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


class HiddenGate(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def parse_scales(values: Sequence[str], default: Sequence[str]) -> list[float]:
    raw = values or list(default)
    scales = sorted({float(value) for value in raw})
    if 0.0 not in scales:
        scales.insert(0, 0.0)
    return scales


def row_minmax(values: torch.Tensor) -> torch.Tensor:
    minimum = values.amin(dim=-1, keepdim=True)
    maximum = values.amax(dim=-1, keepdim=True)
    return (values - minimum) / (maximum - minimum).clamp_min(1.0e-8)


def ablate_scalar(scalar: torch.Tensor, scalar_ablation: str | None) -> torch.Tensor:
    indices = scalar_ablation_indices(scalar_ablation)
    if not indices:
        return scalar
    output = scalar.clone()
    output[..., indices] = 0.0
    return output


def head_hidden_forward(
    *,
    head: AtomSlateTransformer,
    query_z: torch.Tensor,
    doc_z: torch.Tensor,
    atom_scores: torch.Tensor,
    bm25_scores: torch.Tensor,
    scalar_ablation: str | None,
) -> dict[str, torch.Tensor]:
    doc_pool = head.pool_atoms(doc_z)
    overlap_z = doc_z * (query_z > 0.0).to(dtype=doc_z.dtype).unsqueeze(1)
    product_z = doc_z * query_z.unsqueeze(1)
    overlap_pool = head.pool_atoms(overlap_z)
    product_pool = head.pool_atoms(product_z)
    scalar = head.scalar_features(
        query_z=query_z,
        doc_z=doc_z,
        atom_scores=atom_scores,
        bm25_scores=bm25_scores,
    )
    scalar = ablate_scalar(scalar, scalar_ablation)
    candidate_input = torch.cat([doc_pool, overlap_pool, product_pool, scalar], dim=-1)
    encoded = head.candidate_encoder(candidate_input)
    slate = head.transformer(encoded)
    raw_delta = head.score_head(slate).squeeze(-1)
    if head.delta_activation == 'tanh':
        unit_delta = torch.tanh(raw_delta)
    else:
        unit_delta = raw_delta
    base = row_minmax(atom_scores) + head.base_bm25_weight * row_minmax(bm25_scores)
    return {
        'base_scores': base,
        'unit_delta': unit_delta,
        'slate': slate,
    }


def inverse_ranks(order: torch.Tensor) -> torch.Tensor:
    ranks = torch.empty_like(order)
    positions = torch.arange(order.shape[-1], device=order.device).unsqueeze(0).expand_as(order)
    ranks.scatter_(1, order, positions)
    return ranks


def gather_positions(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    batch = torch.arange(values.shape[0], device=values.device)
    return values[batch, indices]


def score_summary_features(base: torch.Tensor, unit_delta: torch.Tensor) -> torch.Tensor:
    final = base + unit_delta
    base_sorted = base.sort(dim=-1, descending=True).values
    final_sorted = final.sort(dim=-1, descending=True).values
    base_order = base.argsort(dim=-1, descending=True)
    base_rank = inverse_ranks(base_order)
    max_delta_idx = unit_delta.argmax(dim=-1)
    min_delta_idx = unit_delta.argmin(dim=-1)
    candidates = base.shape[-1]
    max_rank = base_rank.gather(1, max_delta_idx.unsqueeze(-1)).squeeze(-1).float()
    min_rank = base_rank.gather(1, min_delta_idx.unsqueeze(-1)).squeeze(-1).float()
    base_top = base_order[:, 0]
    summary = torch.stack(
        [
            base_sorted[:, 0] - base_sorted[:, min(1, candidates - 1)],
            base_sorted[:, 0] - base_sorted[:, min(4, candidates - 1)],
            base_sorted[:, 0] - base_sorted[:, min(19, candidates - 1)],
            base.std(dim=-1, unbiased=False),
            base.amax(dim=-1) - base.amin(dim=-1),
            unit_delta.abs().mean(dim=-1),
            unit_delta.abs().amax(dim=-1),
            unit_delta.std(dim=-1, unbiased=False),
            unit_delta.amax(dim=-1) - unit_delta.amin(dim=-1),
            (unit_delta > 0.0).float().mean(dim=-1),
            (unit_delta < 0.0).float().mean(dim=-1),
            unit_delta.gather(1, base_top.unsqueeze(-1)).squeeze(-1),
            (max_rank + 1.0) / float(candidates),
            (min_rank + 1.0) / float(candidates),
            final_sorted[:, 0] - final_sorted[:, min(1, candidates - 1)],
            final_sorted[:, 0] - final_sorted[:, min(19, candidates - 1)],
            final.std(dim=-1, unbiased=False),
            final.amax(dim=-1) - final.amin(dim=-1),
        ],
        dim=-1,
    )
    return summary


def hidden_feature_tensor(slate: torch.Tensor, base: torch.Tensor, unit_delta: torch.Tensor) -> torch.Tensor:
    final = base + unit_delta
    base_top = base.argmax(dim=-1)
    final_top = final.argmax(dim=-1)
    delta_top = unit_delta.argmax(dim=-1)
    return torch.cat(
        [
            slate.mean(dim=1),
            slate.amax(dim=1),
            gather_positions(slate, base_top),
            gather_positions(slate, final_top),
            gather_positions(slate, delta_top),
            score_summary_features(base, unit_delta),
        ],
        dim=-1,
    )


def score_bank_hidden(
    *,
    head: AtomSlateTransformer,
    retriever: torch.nn.Module,
    bank: OodEvalBank,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str,
) -> dict[str, torch.Tensor]:
    atom_chunks: list[torch.Tensor] = []
    base_chunks: list[torch.Tensor] = []
    unit_delta_chunks: list[torch.Tensor] = []
    feature_chunks: list[torch.Tensor] = []
    rows = torch.arange(bank.kept_rows, dtype=torch.long)
    head.eval()
    retriever.eval()
    with torch.no_grad():
        for start in range(0, bank.kept_rows, int(batch_size)):
            batch_rows = rows[start: start + int(batch_size)]
            out = retriever(
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            atom_scores = out.scores.detach().float()
            payload = head_hidden_forward(
                head=head,
                query_z=out.query.z.detach().float(),
                doc_z=out.docs.z.detach().float(),
                atom_scores=atom_scores,
                bm25_scores=bank.bm25_scores[batch_rows].to(device),
                scalar_ablation=scalar_ablation,
            )
            features = hidden_feature_tensor(
                payload['slate'],
                payload['base_scores'],
                payload['unit_delta'],
            )
            atom_chunks.append(atom_scores.detach().cpu())
            base_chunks.append(payload['base_scores'].detach().cpu())
            unit_delta_chunks.append(payload['unit_delta'].detach().cpu())
            feature_chunks.append(features.detach().cpu())
    return {
        'atom_scores': torch.cat(atom_chunks, dim=0),
        'base_scores': torch.cat(base_chunks, dim=0),
        'unit_delta': torch.cat(unit_delta_chunks, dim=0),
        'features': torch.cat(feature_chunks, dim=0),
    }


def labels(rows: Sequence[dict[str, Any]], scale: float, margin: float) -> torch.Tensor:
    suffix = scale_key(scale_label(scale))
    return torch.tensor(
        [
            1.0
            if safe_float(row.get(f'delta_{METRIC}_scale{suffix}')) > float(margin)
            else 0.0
            for row in rows
        ],
        dtype=torch.float32,
    )


def normalize_train(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True)
    std = torch.where(std < 1.0e-9, torch.ones_like(std), std)
    return (x - mean) / std, mean, std


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std


def train_model(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    hidden_dim: int,
    dropout: float,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
) -> tuple[HiddenGate, list[dict[str, float]]]:
    torch.manual_seed(seed)
    random.seed(seed)
    model = HiddenGate(input_dim=x.shape[-1], hidden_dim=hidden_dim, dropout=dropout).to(device)
    x = x.to(device)
    y = y.to(device)
    pos = y.sum().clamp_min(1.0)
    neg = (y.numel() - y.sum()).clamp_min(1.0)
    pos_weight = neg / pos
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict[str, float]] = []
    for epoch in range(1, max(1, int(epochs)) + 1):
        model.train()
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 10) == 0:
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                pred = probs >= 0.5
                history.append(
                    {
                        'epoch': float(epoch),
                        'loss': float(loss.detach().cpu()),
                        'accuracy_at_0p5': float((pred == (y > 0.5)).float().mean().cpu()),
                        'positive_rate_at_0p5': float(pred.float().mean().cpu()),
                    },
                )
    return model, history


def predict(
    model: HiddenGate,
    x: torch.Tensor,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> list[float]:
    model.eval()
    with torch.no_grad():
        logits = model(normalize(x, mean, std).to(device))
        probs = torch.sigmoid(logits).detach().cpu().tolist()
    return [float(value) for value in probs]


def tune_threshold(
    rows: Sequence[dict[str, Any]],
    probs: Sequence[float],
    *,
    scale: float,
    large_loss_weight: float,
    negative_rate_weight: float,
) -> tuple[float, dict[str, Any]]:
    best_threshold = 0.50
    best_summary: dict[str, Any] | None = None
    best_score = -float('inf')
    for threshold in [index / 100.0 for index in range(5, 96, 5)]:
        policy_rows = select_gate_policy(
            rows,
            probs=probs,
            threshold=threshold,
            scale=scale,
            name=f'tune_hidden_scale{scale_key(scale_label(scale))}',
        )
        summary = policy_breakdowns(policy_rows)['all']
        negative_rate = summary['negative_rows'] / max(1, summary['rows'])
        score = (
            safe_float(summary['mean_delta_ndcg@20'])
            - float(large_loss_weight) * safe_float(summary['large_loss_rate'])
            - float(negative_rate_weight) * negative_rate
        )
        if score > best_score:
            best_threshold = threshold
            best_summary = summary
            best_score = score
    assert best_summary is not None
    return best_threshold, {'selection_score': best_score, **best_summary}


def format_float(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:+.6f}' if math.isfinite(value) and abs(value) > 1.0e-12 else '0.000000'
    return str(value)


def markdown_table(rows: Sequence[dict[str, Any]], columns: Sequence[tuple[str, str]]) -> list[str]:
    lines = [
        '| ' + ' | '.join(title for title, _key in columns) + ' |',
        '| ' + ' | '.join('---' for _title, _key in columns) + ' |',
    ]
    for row in rows:
        lines.append(
            '| ' + ' | '.join(format_float(row.get(key, '')) for _title, key in columns) + ' |',
        )
    return lines


def compact_row(policy: str, split_name: str, summary: dict[str, Any]) -> dict[str, Any]:
    all_summary = summary['all']
    selected = summary.get('selected_scale_counts', {})
    return {
        'policy': policy,
        'split': split_name,
        'rows': all_summary['rows'],
        'mean_delta_ndcg@20': all_summary['mean_delta_ndcg@20'],
        'negative_rows': all_summary['negative_rows'],
        'teacher_capture_rate_ndcg@20': all_summary['teacher_capture_rate_ndcg@20'],
        'rank1_demotion_rate': all_summary['rank1_demotion_rate'],
        'large_loss_rate': all_summary['large_loss_rate'],
        'selected_scales': ', '.join(f'{key}:{value}' for key, value in sorted(selected.items())),
    }


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for policy, model in summary['models'].items():
        for split_name, split_summary in model['splits'].items():
            rows.append(compact_row(policy, split_name, split_summary))
    lines = [
        f"# {summary['run_name']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- elapsed_seconds: `{summary['elapsed_seconds']:.2f}`",
        f"- rows: `{summary['row_count']}`",
        f"- hidden_feature_dim: `{summary['hidden_feature_dim']}`",
        f"- scalar_ablation: `{summary['scalar_ablation']}`",
        '',
        '## Hidden Gate Policies',
        '',
        *markdown_table(
            rows,
            [
                ('policy', 'policy'),
                ('split', 'split'),
                ('rows', 'rows'),
                ('mean delta', 'mean_delta_ndcg@20'),
                ('negative rows', 'negative_rows'),
                ('teacher capture', 'teacher_capture_rate_ndcg@20'),
                ('rank1 demotion', 'rank1_demotion_rate'),
                ('large loss', 'large_loss_rate'),
                ('selected scales', 'selected_scales'),
            ],
        ),
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scales = parse_scales(args.scale, DEFAULT_SCALES)
    gate_scales = [scale for scale in parse_scales(args.gate_scale, DEFAULT_GATE_SCALES) if scale > 0.0]
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    head_label, head, init_checkpoint, payload = load_head(
        args.head_checkpoint,
        device,
        delta_scale_override=1.0,
    )
    if args.init_checkpoint is not None:
        init_checkpoint = args.init_checkpoint
    scalar_ablation = resolve_scalar_ablation(str(args.scalar_ablation), payload)
    retriever = load_retriever(init_checkpoint, device=device)
    freeze_module(retriever)
    freeze_module(head)

    all_rows: list[dict[str, Any]] = []
    feature_chunks: list[torch.Tensor] = []
    banks_summary: dict[str, Any] = {}
    for root_index, root in enumerate(args.candidate_root):
        bank = load_ood_eval_bank(
            root,
            name=root_label(root),
            candidate_k=int(args.candidate_k),
            max_rows=int(args.max_rows),
            seed=int(args.seed) + root_index,
        )
        banks_summary[bank.name] = {
            'root': str(root),
            'rows': bank.kept_rows,
            'dropped_rows': bank.dropped_rows,
            'split_group': split_group(bank.name),
        }
        scored = score_bank_hidden(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=scalar_ablation,
        )
        rows_by_scale = scale_metric_rows(
            bank=bank,
            scores=scored,
            scales=scales,
            depth=int(args.candidate_k),
        )
        all_rows.extend(
            runtime_feature_rows(
                bank=bank,
                scores=scored,
                rows_by_scale=rows_by_scale,
                scales=scales,
            ),
        )
        feature_chunks.append(scored['features'])

    features = torch.cat(feature_chunks, dim=0).float()
    train_indices = [index for index, row in enumerate(all_rows) if row.get('split_group') == 'validation']
    test_indices = [index for index, row in enumerate(all_rows) if row.get('split_group') == 'test']
    holdout_indices = [index for index, row in enumerate(all_rows) if row.get('split_group') == 'holdout']
    if len(train_indices) < 2:
        raise ValueError('too few validation rows for training')

    train_x_raw = features[train_indices]
    train_x, feature_mean, feature_std = normalize_train(train_x_raw)
    train_rows = [all_rows[index] for index in train_indices]

    models: dict[str, Any] = {}
    for index, scale in enumerate(gate_scales):
        train_y = labels(train_rows, scale, float(args.gate_label_margin))
        model, history = train_model(
            train_x,
            train_y,
            hidden_dim=int(args.hidden_dim),
            dropout=float(args.dropout),
            epochs=int(args.epochs),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            seed=int(args.seed) + index,
            device=device,
        )
        train_probs = predict(
            model,
            train_x_raw,
            mean=feature_mean,
            std=feature_std,
            device=device,
        )
        threshold, threshold_summary = tune_threshold(
            train_rows,
            train_probs,
            scale=scale,
            large_loss_weight=float(args.large_loss_weight),
            negative_rate_weight=float(args.negative_rate_weight),
        )
        policy = f'hidden_gate_scale{scale_key(scale_label(scale))}'
        model_summary: dict[str, Any] = {
            'scale': scale_label(scale),
            'positive_train_rows': int(train_y.sum().item()),
            'threshold': threshold,
            'threshold_train_summary': threshold_summary,
            'history': history,
            'splits': {},
        }
        for split_name, indices in [
            ('validation', train_indices),
            ('test', test_indices),
            ('holdout', holdout_indices),
            ('all', list(range(len(all_rows)))),
        ]:
            if not indices:
                continue
            split_rows_data = [all_rows[row_index] for row_index in indices]
            probs = predict(
                model,
                features[indices],
                mean=feature_mean,
                std=feature_std,
                device=device,
            )
            policy_rows = select_gate_policy(
                split_rows_data,
                probs=probs,
                threshold=threshold,
                scale=scale,
                name=policy,
            )
            model_summary['splits'][split_name] = policy_breakdowns(policy_rows)
        checkpoint_path = args.output_dir / f'{policy}_checkpoint.pt'
        torch.save(
            {
                'kind': 'rankstage_l2_atom_hidden_gate',
                'run_name': str(args.run_name),
                'policy': policy,
                'scale': scale_label(scale),
                'threshold': float(threshold),
                'hidden_feature_dim': int(features.shape[-1]),
                'hidden_dim': int(args.hidden_dim),
                'dropout': float(args.dropout),
                'model_state': {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                'feature_mean': feature_mean.detach().cpu(),
                'feature_std': feature_std.detach().cpu(),
                'head_checkpoint': str(args.head_checkpoint),
                'head_label': head_label,
                'init_checkpoint': str(init_checkpoint),
                'scalar_ablation': scalar_ablation,
                'gate_label_margin': float(args.gate_label_margin),
                'config': {
                    'candidate_k': int(args.candidate_k),
                    'epochs': int(args.epochs),
                    'gate_label_margin': float(args.gate_label_margin),
                    'large_loss_weight': float(args.large_loss_weight),
                    'negative_rate_weight': float(args.negative_rate_weight),
                    'lr': float(args.lr),
                    'weight_decay': float(args.weight_decay),
                    'seed': int(args.seed),
                },
            },
            checkpoint_path,
        )
        model_summary['checkpoint'] = str(checkpoint_path)
        models[policy] = model_summary

    output_summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'device': str(device),
        'head_checkpoint': str(args.head_checkpoint),
        'head_label': head_label,
        'head_payload_architecture': payload.get('architecture'),
        'init_checkpoint': str(init_checkpoint),
        'scalar_ablation': scalar_ablation,
        'scalar_ablation_request': str(args.scalar_ablation),
        'candidate_k': int(args.candidate_k),
        'candidate_roots': [str(root) for root in args.candidate_root],
        'banks': banks_summary,
        'scales': [scale_label(scale) for scale in scales],
        'gate_scales': [scale_label(scale) for scale in gate_scales],
        'row_count': len(all_rows),
        'hidden_feature_dim': int(features.shape[-1]),
        'train_rows': len(train_indices),
        'test_rows': len(test_indices),
        'holdout_rows': len(holdout_indices),
        'hidden_dim': int(args.hidden_dim),
        'epochs': int(args.epochs),
        'lr': float(args.lr),
        'weight_decay': float(args.weight_decay),
        'dropout': float(args.dropout),
        'models': models,
        'outputs': {
            'summary_json': str(args.output_dir / 'rankstage_l2_atom_hidden_gate_summary.json'),
            'summary_md': str(args.output_dir / 'rankstage_l2_atom_hidden_gate_summary.md'),
        },
    }
    write_json(args.output_dir / 'rankstage_l2_atom_hidden_gate_summary.json', output_summary)
    write_markdown(args.output_dir / 'rankstage_l2_atom_hidden_gate_summary.md', output_summary)
    print(
        json.dumps(
            {
                'elapsed_seconds': output_summary['elapsed_seconds'],
                'hidden_feature_dim': output_summary['hidden_feature_dim'],
                'output_dir': str(args.output_dir),
                'row_count': len(all_rows),
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
