#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffsae.losses import score_kl_distillation_loss
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    group_indices,
    load_candidate_bank,
    summarize_bank,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m130_bm25sae_stage_b_train import (
    bm25_noharm_pairwise_loss,
    hard_negative_pairwise_loss,
    positive_weighted_multi_ce,
    row_minmax,
    teacher_rank_pairwise_loss,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-s21-atom-head-v1'

FEATURE_NAMES = [
    'atom_score_norm',
    'bm25_norm',
    'atom_minus_bm25',
    'overlap_frac',
    'overlap_mass_norm',
    'product_mass_norm',
    'doc_l1_norm',
    'doc_l0_norm',
    'doc_max_norm',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a frozen-SAE atom-feature rerank head on candidate roots.',
    )
    parser.add_argument('--train-root', type=Path, required=True)
    parser.add_argument('--eval-root', type=Path, required=True)
    parser.add_argument('--test-root', action='append', type=Path, default=[])
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--eval-batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument(
        '--head-mode',
        choices=('feature_linear', 'diag_atom'),
        default='feature_linear',
    )
    parser.add_argument('--head-hidden', type=int, default=0)
    parser.add_argument('--n-features', type=int, default=16384)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--loss-multi-ce', type=float, default=0.80)
    parser.add_argument('--loss-teacher-kl', type=float, default=0.15)
    parser.add_argument('--loss-teacher-rank-pairwise', type=float, default=0.05)
    parser.add_argument('--loss-hard-pairwise', type=float, default=0.00)
    parser.add_argument('--loss-bm25-noharm', type=float, default=0.05)
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument('--teacher-rank-positive-k', type=int, default=8)
    parser.add_argument('--teacher-rank-negative-k', type=int, default=16)
    parser.add_argument('--teacher-rank-margin', type=float, default=0.0)
    parser.add_argument('--bm25-noharm-min-positive', type=float, default=0.75)
    parser.add_argument('--bm25-noharm-margin', type=float, default=0.05)
    parser.add_argument('--bm25-noharm-top-negatives', type=int, default=16)
    parser.add_argument('--selection-label', default='head_model')
    parser.add_argument('--selection-metric', default='ndcg@20')
    parser.add_argument('--selection-hit-k', type=int, default=20)
    parser.add_argument('--selection-hit-weight', type=float, default=1.3)
    parser.add_argument('--selection-mrr-weight', type=float, default=0.8)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--save-checkpoint-steps', default='500,1000')
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42110)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


class AtomRerankHead(nn.Module):
    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        mode: str,
        n_features: int,
        hidden: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.feature_names = list(feature_names)
        self.mode = str(mode)
        self.linear = nn.Linear(len(self.feature_names), 1)
        self.atom_weight: nn.Parameter | None = None
        if self.mode == 'diag_atom':
            self.atom_weight = nn.Parameter(torch.zeros(int(n_features)))
        elif self.mode != 'feature_linear':
            raise ValueError(f'unsupported head mode: {self.mode}')
        self.residual: nn.Module | None = None
        if hidden > 0:
            self.residual = nn.Sequential(
                nn.LayerNorm(len(self.feature_names)),
                nn.Linear(len(self.feature_names), int(hidden)),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(int(hidden), 1),
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        weights = {'bm25_norm': 0.45}
        if self.mode == 'feature_linear':
            weights['atom_score_norm'] = 1.0
        for name, value in weights.items():
            if name in self.feature_names:
                index = self.feature_names.index(name)
                self.linear.weight.data[0, index] = float(value)
        if self.residual is not None:
            for module in self.residual.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)
            last = self.residual[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)

    def forward(
        self,
        features: torch.Tensor,
        atom_pair_products: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scores = self.linear(features).squeeze(-1)
        if self.atom_weight is not None:
            if atom_pair_products is None:
                raise RuntimeError('diag_atom head requires atom pair products')
            weighted_atom = torch.einsum(
                'bcf,f->bc',
                atom_pair_products.float(),
                torch.exp(self.atom_weight.float().clamp(-5.0, 5.0)),
            )
            scores = scores + row_minmax(weighted_atom)
        if self.residual is not None:
            scores = scores + self.residual(features).squeeze(-1)
        return scores


def rank_metrics_with_ndcg(
    scores: torch.Tensor,
    labels: torch.Tensor,
    graded_labels: torch.Tensor | None = None,
    *,
    ks: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, float]:
    order = scores.float().argsort(dim=-1, descending=True)
    binary = (labels.float() > 0.0).float()
    graded = labels.float() if graded_labels is None else graded_labels.float()
    sorted_binary = binary.gather(1, order)
    sorted_graded = graded.gather(1, order)
    ideal_graded = graded.sort(dim=-1, descending=True).values
    total = max(1, int(labels.shape[0]))
    metrics: dict[str, float] = {}
    for k in ks:
        use_k = min(int(k), int(labels.shape[1]))
        metrics[f'hit@{int(k)}'] = float(
            (sorted_binary[:, :use_k].sum(dim=-1) > 0.0).float().mean(),
        )
        recall_denominator = binary.sum(dim=-1).clamp_min(1.0)
        metrics[f'recall@{int(k)}'] = float(
            (sorted_binary[:, :use_k].sum(dim=-1) / recall_denominator).mean(),
        )
    for k in (10, 20):
        use_k = min(int(k), int(labels.shape[1]))
        window = sorted_binary[:, :use_k] > 0.0
        first = window.float().argmax(dim=-1)
        has_hit = window.sum(dim=-1) > 0
        metrics[f'mrr@{int(k)}'] = float(
            ((1.0 / (first.float() + 1.0)) * has_hit.float()).sum() / total,
        )
        positions = torch.arange(use_k, dtype=torch.float32).unsqueeze(0) + 2.0
        discounts = torch.log2(positions)
        gains = (torch.pow(2.0, sorted_graded[:, :use_k].clamp_min(0.0)) - 1.0) / discounts
        ideal_gains = (torch.pow(2.0, ideal_graded[:, :use_k].clamp_min(0.0)) - 1.0) / discounts
        dcg = gains.sum(dim=-1)
        ideal = ideal_gains.sum(dim=-1)
        metrics[f'ndcg@{int(k)}'] = float(torch.where(ideal > 0.0, dcg / ideal, dcg * 0.0).mean())
    return metrics


def evaluate_baselines_with_ndcg(
    bank: CandidateBank,
    rows: torch.Tensor,
) -> dict[str, dict[str, float]]:
    labels = bank.labels[rows]
    graded_labels = bank.graded_labels[rows]
    row_order_scores = -torch.arange(
        bank.labels.shape[1],
        dtype=torch.float32,
    ).unsqueeze(0).expand(rows.numel(), -1)
    return {
        'dense': rank_metrics_with_ndcg(bank.dense_scores[rows], labels, graded_labels),
        'bm25': rank_metrics_with_ndcg(bank.bm25_scores[rows], labels, graded_labels),
        'row_order_leak_check': rank_metrics_with_ndcg(row_order_scores, labels, graded_labels),
    }


def selection_metric(
    metrics: dict[str, Any],
    *,
    label: str,
    metric: str,
    hit_k: int,
    hit_weight: float,
    mrr_weight: float,
) -> float:
    group = metrics['all']
    if label not in group:
        raise KeyError(f'selection label not found in eval metrics: {label}')
    selected = group[label]
    if metric == 'legacy_hit_mrr':
        return (
            float(hit_weight) * float(selected[f'hit@{int(hit_k)}'])
            + float(mrr_weight) * float(selected[f'mrr@{int(hit_k)}'])
        )
    if metric not in selected:
        raise KeyError(f'selection metric not found in {label}: {metric}')
    return float(selected[metric])


def freeze_module(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def atom_feature_tensor(
    *,
    retriever: nn.Module,
    query_embeddings: torch.Tensor,
    doc_embeddings: torch.Tensor,
    bm25_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        out = retriever(
            query_emb=query_embeddings,
            doc_embs=doc_embeddings,
            feature_mode='hard',
            retrieval_mode='hard',
        )
        atom_scores = out.scores.float()
        query_z = out.query.z.float().clamp_min(0.0)
        doc_z = out.docs.z.float().clamp_min(0.0)

        query_present = query_z > 0.0
        doc_present = doc_z > 0.0
        query_l0 = query_present.float().sum(dim=-1).clamp_min(1.0)
        overlap = doc_present & query_present.unsqueeze(1)
        overlap_count = overlap.float().sum(dim=-1)
        overlap_frac = overlap_count / query_l0.unsqueeze(-1)

        query_mask = query_present.unsqueeze(1).to(dtype=doc_z.dtype)
        overlap_mass = (doc_z * query_mask).sum(dim=-1)
        product_mass = (doc_z * query_z.unsqueeze(1)).sum(dim=-1)
        query_norm = F.normalize(query_z, dim=-1, eps=1.0e-8)
        doc_norm = F.normalize(doc_z, dim=-1, eps=1.0e-8)
        atom_pair_products = doc_norm * query_norm.unsqueeze(1)
        doc_l1 = doc_z.sum(dim=-1)
        doc_l0 = doc_present.float().sum(dim=-1)
        doc_max = doc_z.amax(dim=-1)

        atom_norm = row_minmax(atom_scores)
        bm25_norm = row_minmax(bm25_scores.float())
        feature_map = {
            'atom_score_norm': atom_norm,
            'bm25_norm': bm25_norm,
            'atom_minus_bm25': atom_norm - bm25_norm,
            'overlap_frac': overlap_frac,
            'overlap_mass_norm': row_minmax(overlap_mass),
            'product_mass_norm': row_minmax(product_mass),
            'doc_l1_norm': row_minmax(doc_l1),
            'doc_l0_norm': row_minmax(doc_l0),
            'doc_max_norm': row_minmax(doc_max),
        }
        features = torch.stack([feature_map[name] for name in FEATURE_NAMES], dim=-1)
    return features.detach(), atom_scores.detach(), atom_pair_products.detach()


def compute_head_scores(
    *,
    head: AtomRerankHead,
    retriever: nn.Module,
    bank: CandidateBank,
    rows: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    features, atom_scores, atom_pair_products = atom_feature_tensor(
        retriever=retriever,
        query_embeddings=bank.query_embeddings[rows].to(device),
        doc_embeddings=bank.doc_embeddings[rows].to(device),
        bm25_scores=bank.bm25_scores[rows].to(device),
    )
    return head(features, atom_pair_products), atom_scores


def evaluate_head(
    *,
    head: AtomRerankHead,
    retriever: nn.Module,
    bank: CandidateBank,
    rows: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    head.eval()
    head_chunks: list[torch.Tensor] = []
    atom_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), int(batch_size)):
            batch_rows = rows[start: start + int(batch_size)]
            head_scores, atom_scores = compute_head_scores(
                head=head,
                retriever=retriever,
                bank=bank,
                rows=batch_rows,
                device=device,
            )
            head_chunks.append(head_scores.detach().cpu())
            atom_chunks.append(atom_scores.detach().cpu())
    labels = bank.labels[rows]
    graded_labels = bank.graded_labels[rows]
    return {
        'head_model': rank_metrics_with_ndcg(
            torch.cat(head_chunks, dim=0),
            labels,
            graded_labels,
        ),
        'atom_score': rank_metrics_with_ndcg(
            torch.cat(atom_chunks, dim=0),
            labels,
            graded_labels,
        ),
        **evaluate_baselines_with_ndcg(bank, rows),
    }


def evaluate_all_groups(
    *,
    head: AtomRerankHead,
    retriever: nn.Module,
    bank: CandidateBank,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for group, rows in group_indices(bank).items():
        output[group] = {
            **evaluate_head(
                head=head,
                retriever=retriever,
                bank=bank,
                rows=rows,
                batch_size=batch_size,
                device=device,
            ),
            'rows': int(rows.numel()),
        }
    return output


def save_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    head: AtomRerankHead,
    event: dict[str, Any],
    train: CandidateBank,
    eval_bank: CandidateBank,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'kind': 'rankstage_l2_frozen_atom_head',
            'schema_version': 1,
            'run_name': str(args.run_name),
            'head_state': head.state_dict(),
            'feature_names': list(FEATURE_NAMES),
            'head_mode': str(args.head_mode),
            'config': {
                **vars(args),
                'train_root': str(args.train_root),
                'eval_root': str(args.eval_root),
                'test_root': [str(path) for path in args.test_root],
                'init_checkpoint': str(args.init_checkpoint),
                'output_dir': str(args.output_dir),
            },
            'event': event,
            'bank_summary': {
                'train': summarize_bank(train),
                'eval': summarize_bank(eval_bank),
            },
        },
        path,
    )


def sample_positions(rows: torch.Tensor, batch_size: int) -> torch.Tensor:
    return rows[torch.randint(0, int(rows.numel()), (int(batch_size),))]


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train = load_candidate_bank(
        args.train_root,
        name='train',
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_train_rows),
        seed=int(args.seed),
    )
    eval_bank = load_candidate_bank(
        args.eval_root,
        name='eval',
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_eval_rows),
        seed=int(args.seed) + 1,
    )
    test_banks = [
        load_candidate_bank(
            path,
            name=path.name,
            candidate_k=int(args.candidate_k),
            max_rows=0,
            seed=int(args.seed) + 10 + index,
        )
        for index, path in enumerate(args.test_root)
    ]

    retriever = load_retriever(args.init_checkpoint, device=device)
    freeze_module(retriever)
    frozen_trainable = sum(
        int(parameter.requires_grad)
        for parameter in retriever.parameters()
    )
    if frozen_trainable != 0:
        raise RuntimeError('retriever freeze failed; trainable parameters remain')

    head = AtomRerankHead(
        feature_names=FEATURE_NAMES,
        mode=str(args.head_mode),
        n_features=int(args.n_features),
        hidden=int(args.head_hidden),
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    train_rows = torch.arange(train.kept_rows, dtype=torch.long)
    checkpoint_steps = {
        int(value)
        for value in str(args.save_checkpoint_steps).split(',')
        if value.strip()
    }
    events_path = args.output_dir / 'events.jsonl'
    best_path = args.output_dir / 'rankstage_l2_frozen_atom_head_best.pt'
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    saved_step_checkpoints: dict[str, str] = {}

    def emit_eval(step: int, loss_payload: dict[str, float] | None = None) -> None:
        nonlocal best_metric
        nonlocal best_event
        eval_groups = evaluate_all_groups(
            head=head,
            retriever=retriever,
            bank=eval_bank,
            batch_size=int(args.eval_batch_size),
            device=device,
        )
        metric = selection_metric(
            eval_groups,
            label=str(args.selection_label),
            metric=str(args.selection_metric),
            hit_k=int(args.selection_hit_k),
            hit_weight=float(args.selection_hit_weight),
            mrr_weight=float(args.selection_mrr_weight),
        )
        event: dict[str, Any] = {
            'elapsed_seconds': time.perf_counter() - started,
            'event': 'eval',
            'feature_names': list(FEATURE_NAMES),
            'run_name': str(args.run_name),
            'selection_label': str(args.selection_label),
            'selection_metric_name': str(args.selection_metric),
            'step': int(step),
            'selection_metric': float(metric),
            'eval': eval_groups,
            'trainable_parameters': {
                'head': int(sum(p.numel() for p in head.parameters() if p.requires_grad)),
                'retriever': int(sum(p.numel() for p in retriever.parameters() if p.requires_grad)),
            },
        }
        if loss_payload:
            event.update(loss_payload)
        with events_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(event, sort_keys=True) + '\n')
        print(json.dumps(event, sort_keys=True), flush=True)
        if metric > best_metric:
            best_metric = float(metric)
            best_event = event
            save_checkpoint(
                best_path,
                args=args,
                head=head,
                event=event,
                train=train,
                eval_bank=eval_bank,
            )
        if step in checkpoint_steps:
            step_path = args.output_dir / f'rankstage_l2_frozen_atom_head_step{step}.pt'
            save_checkpoint(
                step_path,
                args=args,
                head=head,
                event=event,
                train=train,
                eval_bank=eval_bank,
            )
            saved_step_checkpoints[str(step)] = str(step_path)

    if events_path.exists():
        events_path.unlink()
    emit_eval(0)

    last_losses: dict[str, float] = {}
    head.train()
    for step in range(1, int(args.steps) + 1):
        positions = sample_positions(train_rows, int(args.batch_size))
        scores, _atom_scores = compute_head_scores(
            head=head,
            retriever=retriever,
            bank=train,
            rows=positions,
            device=device,
        )
        labels = train.labels[positions].to(device).float()
        dense_scores = train.dense_scores[positions].to(device).float()
        bm25_scores = train.bm25_scores[positions].to(device).float()
        row_weights = train.row_weights[positions].to(device).float()
        zero = scores.sum() * 0.0

        loss_multi = (
            positive_weighted_multi_ce(
                scores,
                labels,
                row_weights,
                temperature=float(args.ce_temperature),
            )
            if float(args.loss_multi_ce) != 0.0
            else zero
        )
        loss_teacher = (
            score_kl_distillation_loss(
                scores,
                dense_scores,
                temperature=float(args.distill_temperature),
            )
            if float(args.loss_teacher_kl) != 0.0
            else zero
        )
        loss_teacher_rank = (
            teacher_rank_pairwise_loss(
                scores,
                dense_scores,
                labels,
                positive_k=int(args.teacher_rank_positive_k),
                negative_k=int(args.teacher_rank_negative_k),
                margin=float(args.teacher_rank_margin),
            )
            if float(args.loss_teacher_rank_pairwise) != 0.0
            else zero
        )
        loss_hard = (
            hard_negative_pairwise_loss(
                scores,
                labels,
                top_negatives=int(args.bm25_noharm_top_negatives),
            )
            if float(args.loss_hard_pairwise) != 0.0
            else zero
        )
        loss_bm25_noharm = (
            bm25_noharm_pairwise_loss(
                scores,
                labels,
                bm25_scores,
                min_positive_bm25=float(args.bm25_noharm_min_positive),
                margin=float(args.bm25_noharm_margin),
                top_negatives=int(args.bm25_noharm_top_negatives),
            )
            if float(args.loss_bm25_noharm) != 0.0
            else zero
        )
        loss = (
            float(args.loss_multi_ce) * loss_multi
            + float(args.loss_teacher_kl) * loss_teacher
            + float(args.loss_teacher_rank_pairwise) * loss_teacher_rank
            + float(args.loss_hard_pairwise) * loss_hard
            + float(args.loss_bm25_noharm) * loss_bm25_noharm
        )
        if not bool(torch.isfinite(loss).all()):
            raise FloatingPointError('non-finite frozen atom head loss')

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        head.train()
        last_losses = {
            'loss': float(loss.detach().cpu()),
            'loss_multi_ce': float(loss_multi.detach().cpu()),
            'loss_teacher_kl': float(loss_teacher.detach().cpu()),
            'loss_teacher_rank_pairwise': float(loss_teacher_rank.detach().cpu()),
            'loss_hard_pairwise': float(loss_hard.detach().cpu()),
            'loss_bm25_noharm': float(loss_bm25_noharm.detach().cpu()),
        }

        should_eval = (
            step == int(args.steps)
            or (int(args.eval_every) > 0 and step % int(args.eval_every) == 0)
        )
        if should_eval:
            emit_eval(step, last_losses)
            head.train()

    test_results: dict[str, Any] = {}
    best_payload = torch.load(best_path, map_location='cpu', weights_only=False)
    head.load_state_dict(best_payload['head_state'])
    head.to(device)
    for bank in test_banks:
        test_results[bank.name] = evaluate_all_groups(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
        )

    summary = {
        'best_event': best_event,
        'best_metric': float(best_metric),
        'best_path': str(best_path),
        'elapsed_seconds': time.perf_counter() - started,
        'feature_names': list(FEATURE_NAMES),
        'frozen_retriever_checkpoint': str(args.init_checkpoint),
        'run_name': str(args.run_name),
        'saved_step_checkpoints': saved_step_checkpoints,
        'test': test_results,
        'trainable_parameters': {
            'head': int(sum(p.numel() for p in head.parameters() if p.requires_grad)),
            'retriever': int(sum(p.numel() for p in retriever.parameters() if p.requires_grad)),
        },
        'train_summary': summarize_bank(train),
        'eval_summary': summarize_bank(eval_bank),
    }
    write_json(args.output_dir / 'rankstage_l2_frozen_atom_head_summary.json', summary)
    print(json.dumps({'best_metric': best_metric, 'output_dir': str(args.output_dir)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
