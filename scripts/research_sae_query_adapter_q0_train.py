#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    load_candidate_bank,
    rank_metrics,
)
from research_sae_m130_bm25sae_stage_b_train import (
    build_retriever,
    final_bm25_sae_scores,
    query_doc_asymmetry_sanity,
    scale_init,
)
from research_sae_p1_qasym_diagnose import first_relevant_rank
from research_sae_query_adapter import QueryAdapterSAE, parameter_count


DEFAULT_TRAIN_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-p1-hardrows-v2-candidate-rows',
)
DEFAULT_EVAL_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-p1-hardrows-v2-eval-candidate-rows',
)
DEFAULT_INIT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-p1-qasym-bias-temp-scalar-v2'
    '/bm25sae_stageb_step3000.pt',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-q0-lora-r4-gated-v1',
)


@dataclass
class EvalSnapshot:
    add_active_count: torch.Tensor
    add_gap_min_to_top96: torch.Tensor
    add_gap_mean_to_top96: torch.Tensor
    add_rank_mean: torch.Tensor
    add_rank_min: torch.Tensor
    delta_logit_abs_all: torch.Tensor
    delta_logit_on_add_atoms: torch.Tensor
    delta_logit_on_drop_atoms: torch.Tensor
    drop_active_count: torch.Tensor
    final_positive_rank: torch.Tensor
    final_scores: torch.Tensor
    gate_value: torch.Tensor
    log_neg_pos_ratio: torch.Tensor
    neg_pos_ratio: torch.Tensor
    positive_overlap: torch.Tensor
    replacement_m_needed: torch.Tensor
    sae_positive_rank: torch.Tensor
    sae_scores: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train Q0 oracle action distillation query adapter.',
    )
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--target-jsonl', type=Path, required=True)
    parser.add_argument('--eval-target-jsonl', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--init-checkpoint', type=Path, default=DEFAULT_INIT_CHECKPOINT)
    parser.add_argument('--run-name', default='ii42-m160a-next-q0-lora-r4-gated-v1')
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--n-features', type=int, default=16384)
    parser.add_argument('--feature-k', type=int, default=96)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--eval-batch-size', type=int, default=48)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--lr', type=float, default=2.0e-4)
    parser.add_argument('--seed', type=int, default=4301)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--query-adapter', choices=['bias', 'bias_temp', 'lora'], default='lora')
    parser.add_argument('--query-adapter-rank', type=int, default=4)
    parser.add_argument('--query-adapter-alpha', type=float, default=4.0)
    parser.add_argument('--query-adapter-dropout', type=float, default=0.0)
    parser.add_argument(
        '--query-adapter-gated',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument('--query-temperature-mode', choices=['scalar', 'per_atom'], default='scalar')
    parser.add_argument('--query-adapter-init-std', type=float, default=0.0)
    parser.add_argument(
        '--load-init-adapter-state',
        action='store_true',
        help='Also load query_sae.adapter.* from --init-checkpoint when structures match.',
    )
    parser.add_argument('--margin-replace', type=float, default=0.2)
    parser.add_argument('--margin-pos', type=float, default=0.2)
    parser.add_argument('--margin-neg', type=float, default=0.1)
    parser.add_argument('--margin-contrib', type=float, default=0.2)
    parser.add_argument(
        '--q0-loss-mode',
        choices=['legacy', 'q0_5_add_only', 'q0_5_delayed_drop'],
        default='legacy',
        help='legacy reproduces Stage-3 Q0; q0_5 modes use add-focused Stage-4 losses.',
    )
    parser.add_argument('--atom-ce-top-k', type=int, default=512)
    parser.add_argument('--rank-ladder-k', type=int, action='append', default=None)
    parser.add_argument('--rank-ladder-weight', type=float, action='append', default=None)
    parser.add_argument('--loss-replace', type=float, default=1.0)
    parser.add_argument('--loss-pos-threshold', type=float, default=0.5)
    parser.add_argument('--loss-neg-threshold', type=float, default=0.25)
    parser.add_argument('--loss-contrib', type=float, default=0.5)
    parser.add_argument('--loss-atom-ce', type=float, default=0.25)
    parser.add_argument('--loss-base-distill', type=float, default=0.01)
    parser.add_argument('--loss-add-abs', type=float, default=2.0)
    parser.add_argument('--loss-add-vs-drop-detached', type=float, default=2.0)
    parser.add_argument('--loss-rank-ladder', type=float, default=1.0)
    parser.add_argument('--loss-oracle-atom-ce', type=float, default=0.5)
    parser.add_argument('--q05-drop-start-step', type=int, default=300)
    parser.add_argument('--q05-contrib-start-step', type=int, default=700)
    parser.add_argument('--contrib-loss-clip', type=float, default=5.0)
    parser.add_argument('--contrib-loss-eps', type=float, default=1.0e-8)
    parser.add_argument(
        '--save-eval-checkpoints',
        action='store_true',
        help='Save bm25sae_q0_step{N}.pt at each eval point for step-wise diagnostics.',
    )
    parser.add_argument(
        '--selection-ratio-penalty',
        type=float,
        default=0.25,
        help='Penalty weight for hard-negative/positive ratio in best-checkpoint selection.',
    )
    parser.add_argument('--initial-sae-scale', type=float, default=1.0)
    parser.add_argument('--initial-bm25-scale', type=float, default=0.45)
    parser.add_argument('--fusion-normalize-sae', action='store_true', default=True)
    parser.add_argument(
        '--fusion-bm25-mode',
        choices=['additive', 'residual', 'excess'],
        default='additive',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[q0_train] {message}', flush=True)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_targets(path: Path) -> dict[str, dict[str, Any]]:
    records = {}
    for row in read_jsonl(path):
        if not row.get('usable_for_q0'):
            continue
        row_id = str(row['row_id'])
        records[row_id] = row
    if not records:
        raise ValueError(f'no usable Q0 targets in {path}')
    return records


def adapter_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        init_checkpoint=args.init_checkpoint,
        n_features=int(args.n_features),
        feature_k=int(args.feature_k),
        retrieval_k=int(args.retrieval_k),
        query_doc_asymmetry=True,
        freeze_doc_sae=True,
        freeze_base_query_sae=True,
        train_query_adapter_only=True,
        query_adapter=str(args.query_adapter),
        query_adapter_rank=int(args.query_adapter_rank),
        query_adapter_alpha=float(args.query_adapter_alpha),
        query_adapter_dropout=float(args.query_adapter_dropout),
        query_adapter_gated=bool(args.query_adapter_gated),
        query_temperature_mode=str(args.query_temperature_mode),
        query_adapter_init_std=float(args.query_adapter_init_std),
        ignore_init_adapter_state=not bool(args.load_init_adapter_state),
    )


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def atom_ids(record: dict[str, Any], key: str) -> list[int]:
    return [int(item['atom']) for item in record.get(key, [])]


def target_scores(record: dict[str, Any]) -> dict[int, float]:
    scores: dict[int, float] = {}
    for item in record.get('o2_target_atoms', []):
        score = float(item.get('target_score') or 0.0)
        if score > 0.0:
            scores[int(item['atom'])] = score
    return scores


def atom_set(record: dict[str, Any], key: str) -> set[int]:
    return set(atom_ids(record, key))


def replacement_m_needed(record: dict[str, Any]) -> int:
    add = len(atom_ids(record, 'add_atoms'))
    drop = len(atom_ids(record, 'drop_atoms'))
    train_m = int(record.get('train_m') or min(add, drop))
    return max(1, min(train_m, add, drop))


def rank_ladder_config(args: argparse.Namespace) -> list[tuple[int, float]]:
    ks = args.rank_ladder_k or [2048, 1024, 512, 256, 128, 96]
    weights = args.rank_ladder_weight or [0.10, 0.20, 0.40, 0.70, 1.00, 1.00]
    if len(ks) != len(weights):
        raise ValueError('--rank-ladder-k and --rank-ladder-weight lengths must match')
    return [(int(k), float(weight)) for k, weight in zip(ks, weights)]


def base_query_activations(
    retriever: torch.nn.Module,
    query: torch.Tensor,
) -> torch.Tensor:
    query_sae = retriever.query_sae
    if isinstance(query_sae, QueryAdapterSAE):
        return query_sae.base_sae.encode(query, mode='hard').activations.detach()
    return query_sae.encode(query, mode='hard').activations.detach()


def indexed_records(
    bank: CandidateBank,
    targets: dict[str, dict[str, Any]],
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    positions: list[int] = []
    records: list[dict[str, Any]] = []
    for index, row_id in enumerate(bank.row_ids):
        record = targets.get(str(row_id))
        if record is None:
            continue
        positions.append(index)
        records.append(record)
    if not positions:
        raise ValueError(f'no target records matched candidate bank {bank.name}')
    return torch.tensor(positions, dtype=torch.long), records


def sample_target_batch(
    positions: torch.Tensor,
    records: Sequence[dict[str, Any]],
    *,
    batch_size: int,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    offsets = torch.randint(0, int(positions.numel()), (int(batch_size),))
    return positions[offsets], [records[int(offset)] for offset in offsets.tolist()]


def pairwise_replace_loss(
    activations: torch.Tensor,
    records: Sequence[dict[str, Any]],
    *,
    margin: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row, record in enumerate(records):
        add = atom_ids(record, 'add_atoms')
        drop = atom_ids(record, 'drop_atoms')
        if not add or not drop:
            continue
        add_values = activations[row, torch.tensor(add, device=activations.device)]
        drop_values = activations[row, torch.tensor(drop, device=activations.device)]
        diff = add_values.unsqueeze(1) - drop_values.unsqueeze(0)
        losses.append(F.softplus(float(margin) - diff).mean())
    if not losses:
        return activations.sum() * 0.0
    return torch.stack(losses).mean()


def add_vs_base_drop_loss(
    activations: torch.Tensor,
    base_activations: torch.Tensor,
    records: Sequence[dict[str, Any]],
    *,
    margin: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row, record in enumerate(records):
        add = atom_ids(record, 'add_atoms')
        drop = atom_ids(record, 'drop_atoms')
        if not add or not drop:
            continue
        add_values = activations[row, torch.tensor(add, device=activations.device)]
        drop_values = base_activations[row, torch.tensor(drop, device=activations.device)]
        diff = add_values.unsqueeze(1) - drop_values.detach().unsqueeze(0)
        losses.append(F.softplus(float(margin) - diff).mean())
    if not losses:
        return activations.sum() * 0.0
    return torch.stack(losses).mean()


def positive_threshold_loss(
    activations: torch.Tensor,
    records: Sequence[dict[str, Any]],
    *,
    threshold: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row, record in enumerate(records):
        add = atom_ids(record, 'add_atoms')
        if not add:
            continue
        values = activations[row, torch.tensor(add, device=activations.device)]
        losses.append(F.relu(threshold[row] + float(margin) - values).mean())
    if not losses:
        return activations.sum() * 0.0
    return torch.stack(losses).mean()


def rank_ladder_loss(
    activations: torch.Tensor,
    base_activations: torch.Tensor,
    records: Sequence[dict[str, Any]],
    *,
    ladder: Sequence[tuple[int, float]],
    margin: float,
) -> torch.Tensor:
    if not ladder:
        return activations.sum() * 0.0
    feature_count = int(base_activations.size(1))
    thresholds: dict[int, torch.Tensor] = {}
    for raw_k, _ in ladder:
        k = min(max(1, int(raw_k)), feature_count)
        if k not in thresholds:
            thresholds[k] = base_activations.topk(k=k, dim=-1).values[:, -1].detach()
    losses: list[torch.Tensor] = []
    for row, record in enumerate(records):
        add = atom_ids(record, 'add_atoms')
        if not add:
            continue
        values = activations[row, torch.tensor(add, device=activations.device)]
        row_losses = []
        for raw_k, weight in ladder:
            k = min(max(1, int(raw_k)), feature_count)
            row_losses.append(
                float(weight) * F.relu(thresholds[k][row] + float(margin) - values).mean(),
            )
        losses.append(torch.stack(row_losses).sum())
    if not losses:
        return activations.sum() * 0.0
    return torch.stack(losses).mean()


def negative_threshold_loss(
    activations: torch.Tensor,
    records: Sequence[dict[str, Any]],
    *,
    threshold: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row, record in enumerate(records):
        neg = atom_ids(record, 'neg_only_atoms')
        if not neg:
            continue
        values = activations[row, torch.tensor(neg, device=activations.device)]
        losses.append(F.relu(values - threshold[row] + float(margin)).mean())
    if not losses:
        return activations.sum() * 0.0
    return torch.stack(losses).mean()


def contribution_log_ratio_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    margin: float,
    clip: float,
    eps: float,
) -> torch.Tensor:
    relevant = labels > 0.0
    positive = scores.masked_fill(~relevant, -1.0e9).amax(dim=-1).clamp_min(0.0)
    hard_negative = scores.masked_fill(relevant, -1.0e9).amax(dim=-1).clamp_min(0.0)
    row_loss = F.relu(
        torch.log(hard_negative + float(eps))
        - torch.log(positive + float(eps))
        + float(margin),
    )
    return row_loss.clamp_max(float(clip)).mean()


def contribution_margin_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    relevant = labels > 0.0
    positive = scores.masked_fill(~relevant, -1.0e9).amax(dim=-1)
    hard_negative = scores.masked_fill(relevant, -1.0e9).amax(dim=-1)
    return F.relu(float(margin) + hard_negative - positive).mean()


def atom_ce_loss(
    activations: torch.Tensor,
    records: Sequence[dict[str, Any]],
    *,
    top_k: int,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    feature_count = int(activations.size(1))
    k = min(max(1, int(top_k)), feature_count)
    top_atoms = activations.topk(k=k, dim=-1).indices
    for row, record in enumerate(records):
        scores = target_scores(record)
        if not scores:
            continue
        pool: list[int] = []
        seen: set[int] = set()
        for atom in top_atoms[row].detach().cpu().tolist():
            if atom not in seen:
                pool.append(int(atom))
                seen.add(int(atom))
        for atom in atom_ids(record, 'o2_target_atoms') + atom_ids(record, 'neg_only_atoms'):
            if atom not in seen:
                pool.append(int(atom))
                seen.add(int(atom))
        target = torch.tensor(
            [float(scores.get(atom, 0.0)) for atom in pool],
            dtype=activations.dtype,
            device=activations.device,
        )
        if float(target.sum().detach().cpu()) <= 0.0:
            continue
        target = target / target.sum().clamp_min(1.0e-12)
        logits = activations[row, torch.tensor(pool, device=activations.device)]
        losses.append(-(target * F.log_softmax(logits, dim=0)).sum())
    if not losses:
        return activations.sum() * 0.0
    return torch.stack(losses).mean()


def oracle_atom_ce_loss(
    activations: torch.Tensor,
    base_activations: torch.Tensor,
    records: Sequence[dict[str, Any]],
    *,
    top_k: int,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    feature_count = int(activations.size(1))
    k = min(max(1, int(top_k)), feature_count)
    base_top_atoms = base_activations.topk(k=k, dim=-1).indices
    for row, record in enumerate(records):
        current = atom_set(record, 'current_query_atoms')
        add = atom_set(record, 'add_atoms')
        drop = atom_set(record, 'drop_atoms')
        neg = atom_set(record, 'neg_only_atoms')
        o2 = atom_set(record, 'o2_target_atoms')
        hard_neg = atom_set(record, 'hard_negative_atoms')
        retained = current - drop
        oracle_top = retained | add

        pool: list[int] = []
        seen: set[int] = set()
        for atom in base_top_atoms[row].detach().cpu().tolist():
            atom = int(atom)
            if atom not in seen:
                pool.append(atom)
                seen.add(atom)
        for source in (oracle_top, o2, neg, hard_neg):
            for atom in sorted(source):
                if atom not in seen:
                    pool.append(int(atom))
                    seen.add(int(atom))
        if not pool:
            continue

        target_logits: list[float] = []
        for atom in pool:
            if atom in add:
                target_logits.append(2.0)
            elif atom in retained:
                target_logits.append(0.5)
            elif atom in drop or atom in neg:
                target_logits.append(-2.0)
            else:
                target_logits.append(-0.5)
        target = F.softmax(
            torch.tensor(
                target_logits,
                dtype=activations.dtype,
                device=activations.device,
            ),
            dim=0,
        )
        logits = activations[row, torch.tensor(pool, device=activations.device)]
        losses.append(-(target * F.log_softmax(logits, dim=0)).sum())
    if not losses:
        return activations.sum() * 0.0
    return torch.stack(losses).mean()


def base_distill_loss(
    retriever: torch.nn.Module,
    query: torch.Tensor,
    adapted_activations: torch.Tensor,
) -> torch.Tensor:
    query_sae = retriever.query_sae
    if not isinstance(query_sae, QueryAdapterSAE):
        return adapted_activations.sum() * 0.0
    with torch.no_grad():
        base = query_sae.base_sae.encode(query, mode='hard').activations
    return F.mse_loss(adapted_activations, base)


def q0_loss(
    *,
    args: argparse.Namespace,
    retriever: torch.nn.Module,
    query: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    activations: torch.Tensor,
    records: Sequence[dict[str, Any]],
    step: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    loss_distill = base_distill_loss(retriever, query, activations)
    if str(args.q0_loss_mode) == 'legacy':
        threshold = activations.topk(k=int(args.feature_k), dim=-1).values[:, -1].detach()
        loss_replace = pairwise_replace_loss(
            activations,
            records,
            margin=float(args.margin_replace),
        )
        loss_pos = positive_threshold_loss(
            activations,
            records,
            threshold=threshold,
            margin=float(args.margin_pos),
        )
        loss_neg = negative_threshold_loss(
            activations,
            records,
            threshold=threshold,
            margin=float(args.margin_neg),
        )
        loss_contrib = contribution_margin_loss(
            scores,
            labels,
            margin=float(args.margin_contrib),
        )
        loss_atom = atom_ce_loss(
            activations,
            records,
            top_k=int(args.atom_ce_top_k),
        )
        loss = (
            float(args.loss_replace) * loss_replace
            + float(args.loss_pos_threshold) * loss_pos
            + float(args.loss_neg_threshold) * loss_neg
            + float(args.loss_contrib) * loss_contrib
            + float(args.loss_atom_ce) * loss_atom
            + float(args.loss_base_distill) * loss_distill
        )
        metrics = {
            'loss_add_abs': 0.0,
            'loss_add_vs_drop_detached': 0.0,
            'loss_atom_ce': float(loss_atom.detach().cpu()),
            'loss_base_distill': float(loss_distill.detach().cpu()),
            'loss_contrib': float(loss_contrib.detach().cpu()),
            'loss_contrib_weight': float(args.loss_contrib),
            'loss_mode': str(args.q0_loss_mode),
            'loss_neg_threshold': float(loss_neg.detach().cpu()),
            'loss_neg_weight': float(args.loss_neg_threshold),
            'loss_pos_threshold': float(loss_pos.detach().cpu()),
            'loss_rank_ladder': 0.0,
            'loss_replace': float(loss_replace.detach().cpu()),
        }
        return loss, metrics

    base_activations = base_query_activations(retriever, query)
    base_threshold = base_activations.topk(
        k=int(args.feature_k),
        dim=-1,
    ).values[:, -1].detach()
    loss_add_abs = positive_threshold_loss(
        activations,
        records,
        threshold=base_threshold,
        margin=float(args.margin_pos),
    )
    loss_add_drop = add_vs_base_drop_loss(
        activations,
        base_activations,
        records,
        margin=float(args.margin_replace),
    )
    loss_ladder = rank_ladder_loss(
        activations,
        base_activations,
        records,
        ladder=rank_ladder_config(args),
        margin=float(args.margin_pos),
    )
    loss_atom = oracle_atom_ce_loss(
        activations,
        base_activations,
        records,
        top_k=int(args.atom_ce_top_k),
    )
    loss_neg = negative_threshold_loss(
        activations,
        records,
        threshold=base_threshold,
        margin=float(args.margin_neg),
    )
    loss_contrib = contribution_log_ratio_loss(
        scores,
        labels,
        margin=float(args.margin_contrib),
        clip=float(args.contrib_loss_clip),
        eps=float(args.contrib_loss_eps),
    )

    if str(args.q0_loss_mode) == 'q0_5_add_only':
        neg_weight = 0.0
        contrib_weight = 0.0
    else:
        neg_weight = (
            float(args.loss_neg_threshold)
            if int(step) >= int(args.q05_drop_start_step)
            else 0.0
        )
        contrib_weight = (
            float(args.loss_contrib)
            if int(step) >= int(args.q05_contrib_start_step)
            else 0.0
        )
    loss = (
        float(args.loss_add_abs) * loss_add_abs
        + float(args.loss_add_vs_drop_detached) * loss_add_drop
        + float(args.loss_rank_ladder) * loss_ladder
        + float(args.loss_oracle_atom_ce) * loss_atom
        + neg_weight * loss_neg
        + contrib_weight * loss_contrib
        + float(args.loss_base_distill) * loss_distill
    )
    metrics = {
        'loss_add_abs': float(loss_add_abs.detach().cpu()),
        'loss_add_vs_drop_detached': float(loss_add_drop.detach().cpu()),
        'loss_atom_ce': float(loss_atom.detach().cpu()),
        'loss_base_distill': float(loss_distill.detach().cpu()),
        'loss_contrib': float(loss_contrib.detach().cpu()),
        'loss_contrib_weight': float(contrib_weight),
        'loss_mode': str(args.q0_loss_mode),
        'loss_neg_threshold': float(loss_neg.detach().cpu()),
        'loss_neg_weight': float(neg_weight),
        'loss_pos_threshold': 0.0,
        'loss_rank_ladder': float(loss_ladder.detach().cpu()),
        'loss_replace': 0.0,
    }
    return loss, metrics


def fixed_fusion(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    return {
        'bm25_scale': scale_init(float(args.initial_bm25_scale)).to(device),
        'bm25_mode': str(args.fusion_bm25_mode),
        'normalize_sae': bool(args.fusion_normalize_sae),
        'sae_scale': scale_init(float(args.initial_sae_scale)).to(device),
    }


def rank_summary(ranks: torch.Tensor, total: int) -> dict[str, float]:
    total = max(1, int(total))
    return {
        'hit@20': float((ranks <= 20).float().mean()),
        'mrr@20': float((((1.0 / ranks.float()) * (ranks <= 20).float()).sum() / total)),
    }


def hard_negative_index(bank: CandidateBank, position: int, record: dict[str, Any], scores: torch.Tensor) -> int:
    del record
    labels = bank.labels[position]
    return int(scores.masked_fill(labels.to(scores.device) > 0.0, -1.0e9).argmax().detach().cpu())


def rank_and_gap_for_atoms(
    activations: torch.Tensor,
    atoms: Sequence[int],
    *,
    threshold: torch.Tensor,
) -> tuple[float, float, float, float]:
    if not atoms:
        return 0.0, 0.0, 0.0, 0.0
    atom_tensor = torch.tensor(list(atoms), device=activations.device)
    values = activations.index_select(0, atom_tensor)
    ranks = (activations.unsqueeze(0) > values.unsqueeze(1)).sum(dim=-1).float() + 1.0
    gaps = threshold - values
    return (
        float(ranks.min().detach().cpu()),
        float(ranks.mean().detach().cpu()),
        float(gaps.min().detach().cpu()),
        float(gaps.mean().detach().cpu()),
    )


def selected_atom_mean(values: torch.Tensor, atoms: Sequence[int]) -> float:
    if not atoms:
        return 0.0
    atom_tensor = torch.tensor(list(atoms), device=values.device)
    return float(values.index_select(0, atom_tensor).mean().detach().cpu())


def query_adapter_gate_values(
    retriever: torch.nn.Module,
    query: torch.Tensor,
) -> torch.Tensor:
    query_sae = retriever.query_sae
    if not isinstance(query_sae, QueryAdapterSAE):
        return torch.zeros((query.size(0),), dtype=query.dtype, device=query.device)
    gate = getattr(query_sae.adapter, 'gate', None)
    if gate is None:
        return torch.ones((query.size(0),), dtype=query.dtype, device=query.device)
    return torch.sigmoid(gate(query)).flatten()


def snapshot(
    *,
    args: argparse.Namespace,
    retriever: torch.nn.Module,
    bank: CandidateBank,
    positions: torch.Tensor,
    records: Sequence[dict[str, Any]],
    batch_size: int,
    device: torch.device,
) -> EvalSnapshot:
    retriever.eval()
    fusion = fixed_fusion(args, device)
    add_active: list[int] = []
    add_gap_min: list[float] = []
    add_gap_mean: list[float] = []
    add_rank_mean: list[float] = []
    add_rank_min: list[float] = []
    delta_abs_all: list[float] = []
    delta_add: list[float] = []
    delta_drop: list[float] = []
    drop_active: list[int] = []
    gate_values: list[float] = []
    log_ratios: list[float] = []
    positive_overlap: list[int] = []
    ratios: list[float] = []
    replacement_m: list[int] = []
    sae_chunks: list[torch.Tensor] = []
    final_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(positions.numel()), batch_size):
            stop = min(start + batch_size, int(positions.numel()))
            batch_positions = positions[start:stop]
            batch_records = records[start:stop]
            out = retriever(
                query_emb=bank.query_embeddings[batch_positions].to(device),
                doc_embs=bank.doc_embeddings[batch_positions].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            final = final_bm25_sae_scores(
                out.scores,
                bank.bm25_scores[batch_positions].to(device),
                sae_scale=fusion['sae_scale'],
                bm25_scale=fusion['bm25_scale'],
                normalize_sae=bool(fusion['normalize_sae']),
                bm25_mode=str(fusion['bm25_mode']),
            )
            sae_chunks.append(out.scores.detach().cpu())
            final_chunks.append(final.detach().cpu())
            query = bank.query_embeddings[batch_positions].to(device)
            query_sae = retriever.query_sae
            if isinstance(query_sae, QueryAdapterSAE):
                base_preactivations = query_sae.base_sae.encoder(query)
            else:
                base_preactivations = out.query.preactivations
            delta_preactivations = out.query.preactivations - base_preactivations
            threshold96 = out.query.activations.topk(
                k=int(args.feature_k),
                dim=-1,
            ).values[:, -1]
            gates = query_adapter_gate_values(retriever, query)
            query_mask = out.query.mask.detach().cpu() > 0.0
            doc_mask = out.docs.mask.detach().cpu() > 0.0
            for local, record in enumerate(batch_records):
                position = int(batch_positions[local])
                add = atom_ids(record, 'add_atoms')
                drop = atom_ids(record, 'drop_atoms')
                add_active.append(int(query_mask[local, add].sum()) if add else 0)
                drop_active.append(int(query_mask[local, drop].sum()) if drop else 0)
                (
                    add_rank_min_value,
                    add_rank_mean_value,
                    add_gap_min_value,
                    add_gap_mean_value,
                ) = rank_and_gap_for_atoms(
                    out.query.activations[local],
                    add,
                    threshold=threshold96[local],
                )
                add_rank_min.append(add_rank_min_value)
                add_rank_mean.append(add_rank_mean_value)
                add_gap_min.append(add_gap_min_value)
                add_gap_mean.append(add_gap_mean_value)
                delta_abs_all.append(
                    float(delta_preactivations[local].abs().mean().detach().cpu()),
                )
                delta_add.append(selected_atom_mean(delta_preactivations[local], add))
                delta_drop.append(selected_atom_mean(delta_preactivations[local], drop))
                gate_values.append(float(gates[local].detach().cpu()))
                replacement_m.append(replacement_m_needed(record))
                pos_idx = int(bank.positive_index[position])
                positive_overlap.append(int((query_mask[local] & doc_mask[local, pos_idx]).sum()))
                neg_idx = hard_negative_index(
                    bank,
                    position,
                    record,
                    out.scores[local].detach().cpu(),
                )
                pos_score = float(out.scores[local, pos_idx].detach().cpu())
                neg_score = float(out.scores[local, neg_idx].detach().cpu())
                ratios.append(neg_score / max(1.0e-8, pos_score))
                log_ratios.append(
                    float(torch.log(
                        torch.tensor(
                            max(0.0, neg_score) + 1.0e-8,
                            dtype=torch.float32,
                        ),
                    ) - torch.log(
                        torch.tensor(
                            max(0.0, pos_score) + 1.0e-8,
                            dtype=torch.float32,
                        ),
                    )),
                )
    sae_scores = torch.cat(sae_chunks, dim=0)
    final_scores = torch.cat(final_chunks, dim=0)
    labels = bank.labels[positions]
    retriever.train()
    return EvalSnapshot(
        add_active_count=torch.tensor(add_active, dtype=torch.float32),
        add_gap_min_to_top96=torch.tensor(add_gap_min, dtype=torch.float32),
        add_gap_mean_to_top96=torch.tensor(add_gap_mean, dtype=torch.float32),
        add_rank_mean=torch.tensor(add_rank_mean, dtype=torch.float32),
        add_rank_min=torch.tensor(add_rank_min, dtype=torch.float32),
        delta_logit_abs_all=torch.tensor(delta_abs_all, dtype=torch.float32),
        delta_logit_on_add_atoms=torch.tensor(delta_add, dtype=torch.float32),
        delta_logit_on_drop_atoms=torch.tensor(delta_drop, dtype=torch.float32),
        drop_active_count=torch.tensor(drop_active, dtype=torch.float32),
        final_positive_rank=first_relevant_rank(final_scores, labels),
        final_scores=final_scores,
        gate_value=torch.tensor(gate_values, dtype=torch.float32),
        log_neg_pos_ratio=torch.tensor(log_ratios, dtype=torch.float32),
        neg_pos_ratio=torch.tensor(ratios, dtype=torch.float32),
        positive_overlap=torch.tensor(positive_overlap, dtype=torch.float32),
        replacement_m_needed=torch.tensor(replacement_m, dtype=torch.float32),
        sae_positive_rank=first_relevant_rank(sae_scores, labels),
        sae_scores=sae_scores,
    )


def compare_snapshot(
    *,
    base: EvalSnapshot,
    current: EvalSnapshot,
    labels: torch.Tensor,
) -> dict[str, Any]:
    final_diff = current.final_scores - base.final_scores
    sae_diff = current.sae_scores - base.sae_scores
    drop_removed = (base.drop_active_count - current.drop_active_count).clamp_min(0.0)
    add_met = current.add_active_count >= current.replacement_m_needed
    drop_met = drop_removed >= current.replacement_m_needed
    rank_ladder_counts = {
        f'add_entered_top{k}_rows': int((current.add_rank_min <= float(k)).sum())
        for k in (2048, 1024, 512, 256, 128, 96)
    }
    return {
        'active_atoms': {
            'add_active_count': summary_1d(current.add_active_count),
            'add_entered_top96_rows': int((current.add_active_count > 0).sum()),
            'add_newly_entered_top96_rows': int(
                (current.add_active_count > base.add_active_count).sum(),
            ),
            'add_gap_mean_to_top96': summary_1d(current.add_gap_mean_to_top96),
            'add_gap_mean_to_top96_delta': summary_1d(
                current.add_gap_mean_to_top96 - base.add_gap_mean_to_top96,
            ),
            'add_gap_min_to_top96': summary_1d(current.add_gap_min_to_top96),
            'add_gap_min_to_top96_delta': summary_1d(
                current.add_gap_min_to_top96 - base.add_gap_min_to_top96,
            ),
            'add_rank_improved_rows': int(
                (current.add_rank_min < base.add_rank_min).sum(),
            ),
            'add_rank_mean': summary_1d(current.add_rank_mean),
            'add_rank_mean_delta': summary_1d(current.add_rank_mean - base.add_rank_mean),
            'add_rank_min': summary_1d(current.add_rank_min),
            'add_rank_min_delta': summary_1d(current.add_rank_min - base.add_rank_min),
            **rank_ladder_counts,
            'drop_active_count': summary_1d(current.drop_active_count),
            'drop_removed_count': summary_1d(drop_removed),
            'drop_removed_from_top96_rows': int(
                (current.drop_active_count < base.drop_active_count).sum(),
            ),
            'paired_replacement': {
                'add_only_success_rows': int((add_met & ~drop_met).sum()),
                'drop_only_success_rows': int((~add_met & drop_met).sum()),
                'neither_success_rows': int((~add_met & ~drop_met).sum()),
                'paired_success_rows': int((add_met & drop_met).sum()),
                'replacement_m_needed': summary_1d(current.replacement_m_needed),
            },
            'positive_overlap': summary_1d(current.positive_overlap),
            'positive_overlap_delta': summary_1d(current.positive_overlap - base.positive_overlap),
            'positive_overlap_increased_rows': int(
                (current.positive_overlap > base.positive_overlap).sum(),
            ),
        },
        'candidate_surface': {
            'final_metrics': rank_metrics(current.final_scores, labels),
            'final_rank_improved_rows': int(
                (current.final_positive_rank < base.final_positive_rank).sum(),
            ),
            'final_score_changed_gt_1e-4_rows': int(
                (final_diff.abs().amax(dim=-1) > 1.0e-4).sum(),
            ),
            'hard_neg_positive_ratio': summary_1d(current.neg_pos_ratio),
            'hard_neg_positive_ratio_delta': summary_1d(
                current.neg_pos_ratio - base.neg_pos_ratio,
            ),
            'hard_neg_positive_log_ratio': summary_1d(current.log_neg_pos_ratio),
            'hard_neg_positive_log_ratio_delta': summary_1d(
                current.log_neg_pos_ratio - base.log_neg_pos_ratio,
            ),
            'sae_metrics': rank_metrics(current.sae_scores, labels),
            'sae_rank_improved_rows': int(
                (current.sae_positive_rank < base.sae_positive_rank).sum(),
            ),
            'sae_score_changed_gt_1e-4_rows': int(
                (sae_diff.abs().amax(dim=-1) > 1.0e-4).sum(),
            ),
        },
        'adapter_diagnostics': {
            'delta_logit_abs_all': summary_1d(current.delta_logit_abs_all),
            'delta_logit_on_add_atoms': summary_1d(current.delta_logit_on_add_atoms),
            'delta_logit_on_drop_atoms': summary_1d(current.delta_logit_on_drop_atoms),
            'delta_logit_on_drop_minus_add': summary_1d(
                current.delta_logit_on_drop_atoms - current.delta_logit_on_add_atoms,
            ),
            'gate': summary_1d(current.gate_value),
        },
        'rows': int(labels.size(0)),
    }


def q0_acceptance(comparison: dict[str, Any]) -> dict[str, Any]:
    active = comparison['active_atoms']
    surface = comparison['candidate_surface']
    paired = active['paired_replacement']
    actual = {
        'add_rank_improved_rows': int(active['add_rank_improved_rows']),
        'add_rank_min_p90': float(active['add_rank_min']['p90']),
        'drop_removed_from_top96_rows': int(active['drop_removed_from_top96_rows']),
        'final_rank_improved_rows': int(surface['final_rank_improved_rows']),
        'final_score_changed_gt_1e-4_rows': int(
            surface['final_score_changed_gt_1e-4_rows'],
        ),
        'hard_neg_positive_ratio_mean': float(
            surface['hard_neg_positive_ratio']['mean'],
        ),
        'hard_neg_positive_ratio_median': float(
            surface['hard_neg_positive_ratio']['median'],
        ),
        'hard_neg_positive_ratio_p95': float(
            surface['hard_neg_positive_ratio']['p95'],
        ),
        'hard_neg_positive_ratio_trimmed_mean_90': float(
            surface['hard_neg_positive_ratio']['trimmed_mean_90'],
        ),
        'log_ratio_p95': float(surface['hard_neg_positive_log_ratio']['p95']),
        'log_ratio_trimmed_mean_90': float(
            surface['hard_neg_positive_log_ratio']['trimmed_mean_90'],
        ),
        'hit@20': float(surface['final_metrics']['hit@20']),
        'paired_replacement_success_rows': int(paired['paired_success_rows']),
        'positive_overlap_increased_rows': int(
            active['positive_overlap_increased_rows'],
        ),
        'target_atom_enters_top96_rows': int(active['add_entered_top96_rows']),
    }
    minimum = {
        'add_rank_improved_rows': 40,
        'final_rank_improved_rows': 30,
        'final_score_changed_gt_1e-4_rows': 50,
        'hard_neg_positive_ratio_median_lt': 2.50,
        'hit@20_gte': 0.06,
        'paired_replacement_success_rows': 25,
        'target_atom_enters_top96_rows': 40,
    }
    ideal = {
        'add_rank_improved_rows': 50,
        'final_rank_improved_rows': 50,
        'hard_neg_positive_ratio_trimmed_mean_90_lt': 2.50,
        'hit@20_gte': 0.10,
        'paired_replacement_success_rows': 40,
        'target_atom_enters_top96_rows': 60,
    }
    minimum_pass = {
        'add_rank_improved_rows': actual['add_rank_improved_rows']
        >= minimum['add_rank_improved_rows'],
        'final_rank_improved_rows': actual['final_rank_improved_rows']
        >= minimum['final_rank_improved_rows'],
        'final_score_changed_gt_1e-4_rows': actual['final_score_changed_gt_1e-4_rows']
        >= minimum['final_score_changed_gt_1e-4_rows'],
        'hard_neg_positive_ratio_median': actual['hard_neg_positive_ratio_median']
        < minimum['hard_neg_positive_ratio_median_lt'],
        'hit@20': actual['hit@20'] >= minimum['hit@20_gte'],
        'paired_replacement_success_rows': actual['paired_replacement_success_rows']
        >= minimum['paired_replacement_success_rows'],
        'target_atom_enters_top96_rows': actual['target_atom_enters_top96_rows']
        >= minimum['target_atom_enters_top96_rows'],
    }
    ideal_pass = {
        'add_rank_improved_rows': actual['add_rank_improved_rows']
        >= ideal['add_rank_improved_rows'],
        'final_rank_improved_rows': actual['final_rank_improved_rows']
        >= ideal['final_rank_improved_rows'],
        'hard_neg_positive_ratio_trimmed_mean_90': (
            actual['hard_neg_positive_ratio_trimmed_mean_90']
            < ideal['hard_neg_positive_ratio_trimmed_mean_90_lt']
        ),
        'hit@20': actual['hit@20'] >= ideal['hit@20_gte'],
        'paired_replacement_success_rows': actual['paired_replacement_success_rows']
        >= ideal['paired_replacement_success_rows'],
        'target_atom_enters_top96_rows': actual['target_atom_enters_top96_rows']
        >= ideal['target_atom_enters_top96_rows'],
    }
    return {
        'actual': actual,
        'ideal': {
            'passed': ideal_pass,
            'passed_all': all(ideal_pass.values()),
            'thresholds': ideal,
        },
        'minimum': {
            'passed': minimum_pass,
            'passed_all': all(minimum_pass.values()),
            'thresholds': minimum,
        },
    }


def summary_1d(values: torch.Tensor) -> dict[str, float]:
    tensor = values.detach().float().cpu().flatten()
    if tensor.numel() == 0:
        return {
            'max': 0.0,
            'mean': 0.0,
            'median': 0.0,
            'min': 0.0,
            'p75': 0.0,
            'p90': 0.0,
            'p95': 0.0,
            'std': 0.0,
            'trimmed_mean_90': 0.0,
        }
    sorted_tensor = tensor.sort().values
    trim_count = max(1, int(0.90 * int(sorted_tensor.numel())))
    return {
        'max': float(tensor.max()),
        'mean': float(tensor.mean()),
        'median': float(tensor.median()),
        'min': float(tensor.min()),
        'p75': float(torch.quantile(tensor, 0.75)),
        'p90': float(torch.quantile(tensor, 0.90)),
        'p95': float(torch.quantile(tensor, 0.95)),
        'std': float(tensor.std(unbiased=False)) if tensor.numel() > 1 else 0.0,
        'trimmed_mean_90': float(sorted_tensor[:trim_count].mean()),
    }


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    retriever: torch.nn.Module,
    event: dict[str, Any],
    sanity: dict[str, Any],
) -> dict[str, Any]:
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            'ignore_init_adapter_state': not bool(args.load_init_adapter_state),
            'model_family': 'bm25sae',
            'p1_sanity': sanity,
            'query_adapter_trainable_params': parameter_count(
                retriever.query_sae.adapter,
                trainable_only=True,
            ) if isinstance(retriever.query_sae, QueryAdapterSAE) else 0,
            'query_doc_asymmetry': True,
            'stage': 'q0_oracle_action_distillation',
        },
    )
    return {
        'best_event': event,
        'config': config,
        'model': retriever.state_dict(),
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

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
        seed=int(args.seed + 1),
    )
    train_targets = load_targets(args.target_jsonl)
    train_positions, train_records = indexed_records(train, train_targets)
    if args.eval_target_jsonl is not None:
        eval_targets = load_targets(args.eval_target_jsonl)
        eval_positions, eval_records = indexed_records(eval_bank, eval_targets)
    else:
        eval_positions, eval_records = train_positions, train_records
        eval_bank = train

    retriever_args = adapter_args(args)
    retriever = build_retriever(args=retriever_args, device=device)
    sanity = query_doc_asymmetry_sanity(
        args=retriever_args,
        retriever=retriever,
        train=train,
        device=device,
    )
    write_json(args.output_dir / 'q0_query_doc_asymmetry_sanity.json', sanity)
    retriever_trainable_params = [
        parameter for parameter in retriever.parameters() if parameter.requires_grad
    ]
    if not retriever_trainable_params:
        raise ValueError('Q0 retriever has no trainable parameters')
    optimizer = torch.optim.AdamW(
        [{'params': retriever_trainable_params}],
        lr=float(args.lr),
        weight_decay=1.0e-4,
    )

    base_eval = snapshot(
        args=args,
        retriever=retriever,
        bank=eval_bank,
        positions=eval_positions,
        records=eval_records,
        batch_size=int(args.eval_batch_size),
        device=device,
    )
    events_path = args.output_dir / 'events.jsonl'
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    best_path = args.output_dir / 'bm25sae_q0_best.pt'
    with events_path.open('w', encoding='utf-8') as event_handle:
        for step in range(1, int(args.steps) + 1):
            batch_positions, batch_records = sample_target_batch(
                train_positions,
                train_records,
                batch_size=int(args.batch_size),
            )
            query = train.query_embeddings[batch_positions].to(device)
            docs = train.doc_embeddings[batch_positions].to(device)
            labels = train.labels[batch_positions].to(device)
            out = retriever(
                query_emb=query,
                doc_embs=docs,
                feature_mode='straight_through',
                retrieval_mode='straight_through',
                tau_features=0.35,
                tau_docs=0.35,
            )
            loss, loss_metrics = q0_loss(
                args=args,
                retriever=retriever,
                query=query,
                scores=out.scores,
                labels=labels,
                activations=out.query.activations,
                records=batch_records,
                step=step,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(retriever_trainable_params, 1.0)
            optimizer.step()

            should_eval = (
                step == 1
                or step == int(args.steps)
                or (int(args.eval_every) > 0 and step % int(args.eval_every) == 0)
            )
            if not should_eval:
                continue
            current_eval = snapshot(
                args=args,
                retriever=retriever,
                bank=eval_bank,
                positions=eval_positions,
                records=eval_records,
                batch_size=int(args.eval_batch_size),
                device=device,
            )
            comparison = compare_snapshot(
                base=base_eval,
                current=current_eval,
                labels=eval_bank.labels[eval_positions],
            )
            active = comparison['active_atoms']
            surface = comparison['candidate_surface']
            if str(args.q0_loss_mode) == 'legacy':
                metric = (
                    active['add_entered_top96_rows']
                    + active['positive_overlap_increased_rows']
                    + surface['final_rank_improved_rows']
                    - float(args.selection_ratio_penalty) * max(
                        0.0,
                        surface['hard_neg_positive_ratio']['mean'],
                    )
                )
            else:
                metric = (
                    1.0 * float(active['add_entered_top96_rows'])
                    + 1.0 * float(active['paired_replacement']['paired_success_rows'])
                    + 0.5 * float(active['add_rank_improved_rows'])
                    - 0.5 * float(
                        surface['hard_neg_positive_log_ratio']['trimmed_mean_90'],
                    )
                    - 0.3 * float(surface['hard_neg_positive_log_ratio']['p95'])
                )
            event = {
                'event': 'eval',
                'loss': float(loss.detach().cpu()),
                **loss_metrics,
                'q0_acceptance': q0_acceptance(comparison),
                'q0_movement': comparison,
                'selection_metric': float(metric),
                'step': int(step),
            }
            event_handle.write(json.dumps(event, sort_keys=True) + '\n')
            event_handle.flush()
            print(json.dumps(event, sort_keys=True), flush=True)
            if metric > best_metric:
                best_metric = float(metric)
                best_event = event
                torch.save(
                    checkpoint_payload(
                        args=args,
                        retriever=retriever,
                        event=event,
                        sanity=sanity,
                    ),
                    best_path,
                )
            if bool(args.save_eval_checkpoints):
                torch.save(
                    checkpoint_payload(
                        args=args,
                        retriever=retriever,
                        event=event,
                        sanity=sanity,
                    ),
                    args.output_dir / f'bm25sae_q0_step{step}.pt',
                )

    summary = {
        'acceptance': (
            None
            if best_event is None
            else best_event.get('q0_acceptance')
        ),
        'best_event': best_event,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'eval_target_rows': int(eval_positions.numel()),
        'run_name': args.run_name,
        'train_target_rows': int(train_positions.numel()),
    }
    write_json(args.output_dir / 'q0_train_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
