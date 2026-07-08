#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    teacher_positive_ce_loss,
    teacher_rank_pairwise_loss,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-s24-atom-transformer-v1'

SCALAR_FEATURE_NAMES = [
    'atom_score_norm',
    'bm25_norm',
    'atom_minus_bm25',
    'original_rank_norm',
    'original_recip_rank',
    'original_log_rank',
    'overlap_frac',
    'overlap_mass_norm',
    'product_mass_norm',
    'doc_l1_norm',
    'doc_l0_norm',
    'doc_max_norm',
]

SCALAR_ABLATION_GROUPS = {
    'none': (),
    'rank': ('original_rank_norm', 'original_recip_rank', 'original_log_rank'),
    'bm25': ('bm25_norm', 'atom_minus_bm25'),
    'all': tuple(SCALAR_FEATURE_NAMES),
}

DEFAULT_POSITIVE_POSITION_SAMPLING_WEIGHTS = (
    'positive@0:0.30,positive@1-4:0.25,positive@5-9:0.20,'
    'positive@10-19:0.15,positive@20+:0.05,none:0.05'
)
DEFAULT_ACTION_SAMPLING_WEIGHTS = (
    'preserve:0.35,rescue:0.30,reorder_within_topk:0.15,'
    'teacher_conflict:0.10,unknown:0.10'
)


def scalar_ablation_indices(spec: str | None) -> list[int]:
    if spec is None or str(spec).strip() in {'', 'none'}:
        return []
    names: list[str] = []
    for raw_part in str(spec).split(','):
        part = raw_part.strip()
        if not part or part == 'none':
            continue
        if part in SCALAR_ABLATION_GROUPS:
            names.extend(SCALAR_ABLATION_GROUPS[part])
        elif part in SCALAR_FEATURE_NAMES:
            names.append(part)
        else:
            raise ValueError(f'unknown scalar ablation feature/group: {part}')
    seen: set[int] = set()
    indices: list[int] = []
    for name in names:
        index = SCALAR_FEATURE_NAMES.index(name)
        if index not in seen:
            indices.append(index)
            seen.add(index)
    return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a frozen-M6E atom slate transformer reranker.',
    )
    parser.add_argument('--train-root', type=Path, required=True)
    parser.add_argument('--eval-root', type=Path, required=True)
    parser.add_argument(
        '--selection-eval-root',
        action='append',
        type=Path,
        default=[],
        help=(
            'Additional candidate roots used only for checkpoint selection. '
            'When present, the selected metric is the worst value across eval '
            'and all selection-eval roots.'
        ),
    )
    parser.add_argument('--test-root', action='append', type=Path, default=[])
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--n-features', type=int, default=0)
    parser.add_argument('--atom-dim', type=int, default=64)
    parser.add_argument('--pool-topk', type=int, default=96)
    parser.add_argument('--d-model', type=int, default=128)
    parser.add_argument('--transformer-layers', type=int, default=2)
    parser.add_argument('--transformer-heads', type=int, default=4)
    parser.add_argument('--transformer-ffn', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--base-bm25-weight', type=float, default=0.45)
    parser.add_argument(
        '--scalar-ablation',
        default='none',
        help=(
            'Comma-separated scalar feature names or groups to zero for both '
            'training and in-run evaluation. Built-in groups: none, rank, '
            'bm25, all.'
        ),
    )
    parser.add_argument(
        '--scalar-dropout',
        default='none',
        help=(
            'Comma-separated scalar feature names or groups to zero stochastically '
            'during training only. Built-in groups: none, rank, bm25, all.'
        ),
    )
    parser.add_argument('--scalar-dropout-prob', type=float, default=0.0)
    parser.add_argument(
        '--delta-activation',
        choices=('linear', 'tanh'),
        default='linear',
    )
    parser.add_argument('--delta-scale', type=float, default=1.0)
    parser.add_argument(
        '--atom-dropout-ids',
        default='',
        help='Comma/whitespace separated atom ids to randomly zero before the rank head.',
    )
    parser.add_argument(
        '--atom-dropout-summary',
        type=Path,
        default=None,
        help='Optional S70 atom_shortcut_summary.json containing mask_sets for atom dropout.',
    )
    parser.add_argument(
        '--atom-dropout-mask-set',
        default='union_mi',
        help='mask_sets key to read from --atom-dropout-summary.',
    )
    parser.add_argument('--atom-dropout-prob', type=float, default=0.0)
    parser.add_argument(
        '--atom-dropout-scope',
        choices=('query', 'doc', 'both'),
        default='both',
    )
    parser.add_argument(
        '--atom-dropout-granularity',
        choices=('atom', 'row'),
        default='atom',
        help='Drop each selected atom independently, or drop all selected atoms per row.',
    )
    parser.add_argument(
        '--atom-dropout-actions',
        default='',
        help='Comma-separated action_semantics values eligible for atom dropout. Empty means all.',
    )
    parser.add_argument(
        '--atom-dropout-label-sources',
        default='',
        help='Comma-separated label_source values eligible for atom dropout. Empty means all.',
    )
    parser.add_argument(
        '--atom-dropout-positive-positions',
        default='',
        help='Comma-separated positive_position_bucket values eligible for atom dropout. Empty means all.',
    )
    parser.add_argument(
        '--atom-dropout-skip-positive-positions',
        default='',
        help='Comma-separated positive_position_bucket values protected from atom dropout.',
    )
    parser.add_argument(
        '--atom-dropout-source-families',
        default='',
        help='Comma-separated source_family values eligible for atom dropout. Empty means all.',
    )
    parser.add_argument('--loss-atom-consistency-kl', type=float, default=0.0)
    parser.add_argument('--loss-atom-consistency-delta-l1', type=float, default=0.0)
    parser.add_argument('--loss-atom-consistency-top1', type=float, default=0.0)
    parser.add_argument('--atom-consistency-temperature', type=float, default=1.0)
    parser.add_argument('--atom-consistency-margin', type=float, default=0.02)
    parser.add_argument('--atom-consistency-top-negatives', type=int, default=16)
    parser.add_argument('--atom-consistency-active-only', action='store_true')
    parser.add_argument('--loss-multi-ce', type=float, default=0.65)
    parser.add_argument('--loss-teacher-kl', type=float, default=0.25)
    parser.add_argument('--loss-teacher-positive-ce', type=float, default=0.0)
    parser.add_argument('--loss-teacher-rank-pairwise', type=float, default=0.10)
    parser.add_argument('--loss-m6e-noharm', type=float, default=0.05)
    parser.add_argument('--loss-bm25-noharm', type=float, default=0.05)
    parser.add_argument('--loss-original-noharm', type=float, default=0.02)
    parser.add_argument('--loss-delta-l1', type=float, default=0.01)
    parser.add_argument('--loss-noop-top1-preserve', type=float, default=0.0)
    parser.add_argument('--loss-noop-delta-l1', type=float, default=0.0)
    parser.add_argument('--loss-qrel-pairwise', type=float, default=0.0)
    parser.add_argument('--loss-guarded-qrel-pairwise', type=float, default=0.0)
    parser.add_argument('--teacher-loss-noop-weight', type=float, default=1.0)
    parser.add_argument(
        '--action-aware-loss',
        action='store_true',
        help=(
            'When set, CE and teacher losses are weighted by row action '
            'semantics instead of using one global target for every row.'
        ),
    )
    parser.add_argument('--action-preserve-ce-weight', type=float, default=1.0)
    parser.add_argument('--action-preserve-teacher-weight', type=float, default=1.0)
    parser.add_argument('--action-rescue-ce-weight', type=float, default=1.0)
    parser.add_argument('--action-rescue-teacher-weight', type=float, default=1.0)
    parser.add_argument('--action-reorder-ce-weight', type=float, default=1.0)
    parser.add_argument('--action-reorder-teacher-weight', type=float, default=1.0)
    parser.add_argument('--action-conflict-ce-weight', type=float, default=1.0)
    parser.add_argument('--action-conflict-teacher-weight', type=float, default=1.0)
    parser.add_argument('--action-unknown-ce-weight', type=float, default=1.0)
    parser.add_argument('--action-unknown-teacher-weight', type=float, default=1.0)
    parser.add_argument(
        '--noop-mask-source',
        choices=(
            'current',
            'explicit',
            'base_teacher',
            'explicit_or_current',
            'explicit_or_base_teacher',
        ),
        default='current',
        help=(
            'Mask used for no-op/preserve losses and teacher-loss downweighting. '
            'The default preserves the historical atom-top1 AND teacher-top1 mask.'
        ),
    )
    parser.add_argument(
        '--preserve-anchor',
        choices=('atom', 'base'),
        default='atom',
        help=(
            'Score surface whose top positive is preserved by noop loss. '
            'The default keeps the historical M6E atom anchor.'
        ),
    )
    parser.add_argument(
        '--sampling-policy',
        choices=(
            'uniform',
            'positive_position_balanced',
            'action_balanced',
            'group_balanced',
        ),
        default='uniform',
        help='Row sampling policy for training batches. Default keeps old uniform sampling.',
    )
    parser.add_argument(
        '--sampling-positive-position-weights',
        default=DEFAULT_POSITIVE_POSITION_SAMPLING_WEIGHTS,
        help='Comma-separated bucket:weight values for positive_position_balanced sampling.',
    )
    parser.add_argument(
        '--sampling-action-weights',
        default=DEFAULT_ACTION_SAMPLING_WEIGHTS,
        help='Comma-separated action:weight values for action_balanced sampling.',
    )
    parser.add_argument(
        '--sampling-group-balanced-fields',
        default='source_family,label_source,positive_position,action',
        help=(
            'Comma-separated CandidateBank metadata fields for group_balanced '
            'sampling. Supported fields: split, source_family, row_category, '
            'label_source, positive_position, action.'
        ),
    )
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument('--teacher-rank-positive-k', type=int, default=8)
    parser.add_argument('--teacher-rank-negative-k', type=int, default=16)
    parser.add_argument('--teacher-rank-margin', type=float, default=0.0)
    parser.add_argument('--teacher-positive-ce-k', type=int, default=1)
    parser.add_argument('--teacher-positive-ce-temperature', type=float, default=0.2)
    parser.add_argument(
        '--teacher-loss-qrel-compatible-only',
        action='store_true',
        help='Apply teacher KL/rank/positive-CE only to rows whose teacher top1 is qrel-positive.',
    )
    parser.add_argument('--noharm-min-positive', type=float, default=0.75)
    parser.add_argument('--noharm-margin', type=float, default=0.05)
    parser.add_argument('--noharm-top-negatives', type=int, default=16)
    parser.add_argument('--noop-margin', type=float, default=0.05)
    parser.add_argument('--noop-top-negatives', type=int, default=16)
    parser.add_argument('--qrel-pairwise-top-negatives', type=int, default=16)
    parser.add_argument('--guarded-qrel-top-negatives', type=int, default=16)
    parser.add_argument('--guarded-qrel-margin', type=float, default=0.0)
    parser.add_argument(
        '--guarded-qrel-actions',
        default='',
        help=(
            'Comma-separated action_semantics values for guarded qrel loss. '
            'Empty means all actions.'
        ),
    )
    parser.add_argument(
        '--guarded-qrel-label-sources',
        default='human_qrel,weak_qrel,qrel_train',
        help=(
            'Comma-separated label_source values eligible for guarded qrel loss. '
            'Empty means all label sources.'
        ),
    )
    parser.add_argument(
        '--guarded-qrel-positive-positions',
        default='',
        help=(
            'Comma-separated positive_position_bucket values for guarded qrel loss. '
            'Empty means all buckets.'
        ),
    )
    parser.add_argument(
        '--guarded-qrel-source-families',
        default='',
        help='Comma-separated source_family values for guarded qrel loss. Empty means all families.',
    )
    parser.add_argument(
        '--guarded-qrel-label-source-weights',
        default='human_qrel:1.0,qrel_train:1.0,weak_qrel:0.25,unknown:0.0,qwen_teacher_pseudo:0.0,qwen_pseudo:0.0',
        help=(
            'Comma-separated label_source:weight values for guarded qrel loss. '
            'Rows whose label source weight is <=0 are skipped.'
        ),
    )
    parser.add_argument('--selection-label', default='head_model')
    parser.add_argument('--selection-metric', default='ndcg@20')
    parser.add_argument(
        '--selection-aggregate',
        choices=('all', 'source_family_macro', 'group_min', 'worst_group_delta'),
        default='all',
    )
    parser.add_argument('--selection-min-group-rows', type=int, default=1)
    parser.add_argument(
        '--selection-group-prefixes',
        default='family:',
        help=(
            'Comma-separated group key prefixes for group_min/worst_group_delta '
            'selection, e.g. action:,positive_position:,family:,label_source:.'
        ),
    )
    parser.add_argument(
        '--selection-baseline-label',
        default='m6e_atom',
        help='Baseline label used by worst_group_delta selection.',
    )
    parser.add_argument(
        '--rollback-on-selection-regression',
        action='store_true',
        help=(
            'After each eval, restore the last accepted head/optimizer state '
            'when the selection metric regresses below the accepted metric.'
        ),
    )
    parser.add_argument(
        '--rollback-min-delta',
        type=float,
        default=0.0,
        help='Required selection-metric improvement over the last accepted state.',
    )
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--save-checkpoint-steps', default='500,1000')
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--indexed-doc-bank', action='store_true')
    parser.add_argument('--seed', type=int, default=42410)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def infer_n_features(checkpoint: Path) -> int:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    if config.get('n_features'):
        return int(config['n_features'])
    state = payload.get('model') or {}
    for key in ('query_sae.encoder.weight', 'query_sae.decoder.weight'):
        value = state.get(key)
        if value is not None:
            return int(value.shape[0])
    raise ValueError(f'cannot infer n_features from checkpoint: {checkpoint}')


def freeze_module(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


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


def score_kl_distillation_loss(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    temp = max(float(temperature), 1.0e-6)
    student_logp = F.log_softmax(scores.float() / temp, dim=-1)
    teacher_prob = F.softmax(teacher_scores.float().detach() / temp, dim=-1)
    return F.kl_div(student_logp, teacher_prob, reduction='batchmean') * (temp * temp)


def zero_like_loss(scores: torch.Tensor) -> torch.Tensor:
    return scores.float().sum() * 0.0


def top1_positive_mask(labels: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    labels = labels.to(device=scores.device, dtype=torch.bool)
    top = scores.float().argmax(dim=-1, keepdim=True)
    return labels.gather(dim=-1, index=top).squeeze(-1)


def masked_loss_or_zero(
    scores: torch.Tensor,
    mask: torch.Tensor,
    loss_fn: Any,
) -> torch.Tensor:
    mask = mask.to(device=scores.device, dtype=torch.bool)
    if not bool(mask.any()):
        return zero_like_loss(scores)
    return loss_fn(mask)


def select_noop_mask(
    *,
    labels: torch.Tensor,
    atom_scores: torch.Tensor,
    base_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    explicit_preserve: torch.Tensor,
    source: str,
) -> dict[str, torch.Tensor]:
    current = (
        top1_positive_mask(labels, atom_scores.detach())
        & top1_positive_mask(labels, teacher_scores.detach())
    )
    base_teacher = (
        top1_positive_mask(labels, base_scores.detach())
        & top1_positive_mask(labels, teacher_scores.detach())
    )
    explicit = explicit_preserve.to(device=labels.device, dtype=torch.bool)
    if source == 'current':
        selected = current
    elif source == 'explicit':
        selected = explicit
    elif source == 'base_teacher':
        selected = base_teacher
    elif source == 'explicit_or_current':
        selected = explicit | current
    elif source == 'explicit_or_base_teacher':
        selected = explicit | base_teacher
    else:
        raise ValueError(f'unknown noop mask source: {source}')
    return {
        'selected': selected,
        'current': current,
        'base_teacher': base_teacher,
        'explicit': explicit,
    }


def weighted_action_loss(
    scores: torch.Tensor,
    noop_mask: torch.Tensor,
    noop_weight: float,
    loss_fn: Any,
) -> torch.Tensor:
    noop_mask = noop_mask.to(device=scores.device, dtype=torch.bool)
    move_mask = ~noop_mask
    noop_weight = float(noop_weight)
    if noop_weight >= 0.999:
        return loss_fn(torch.ones_like(noop_mask, dtype=torch.bool))
    pieces: list[torch.Tensor] = []
    weights: list[float] = []
    if bool(move_mask.any()):
        pieces.append(loss_fn(move_mask))
        weights.append(1.0)
    if noop_weight > 0.0 and bool(noop_mask.any()):
        pieces.append(loss_fn(noop_mask))
        weights.append(noop_weight)
    if not pieces:
        return zero_like_loss(scores)
    total = sum(piece * weight for piece, weight in zip(pieces, weights))
    return total / max(sum(weights), 1.0e-6)


def batch_action_masks(
    bank: CandidateBank,
    rows: torch.Tensor,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    actions = [str(bank.action_semantics[int(row)]) for row in rows.detach().cpu().tolist()]
    output = {
        'preserve': torch.tensor(
            [action == 'preserve' for action in actions],
            dtype=torch.bool,
            device=device,
        ),
        'rescue': torch.tensor(
            [action == 'rescue' for action in actions],
            dtype=torch.bool,
            device=device,
        ),
        'reorder': torch.tensor(
            [action == 'reorder_within_topk' for action in actions],
            dtype=torch.bool,
            device=device,
        ),
        'conflict': torch.tensor(
            [action == 'teacher_conflict' for action in actions],
            dtype=torch.bool,
            device=device,
        ),
    }
    known = output['preserve'] | output['rescue'] | output['reorder'] | output['conflict']
    output['unknown'] = ~known
    return output


def weighted_masked_loss(
    scores: torch.Tensor,
    masks: dict[str, torch.Tensor],
    weights: dict[str, float],
    loss_fn: Any,
) -> torch.Tensor:
    pieces: list[torch.Tensor] = []
    active_weights: list[float] = []
    for key in ('preserve', 'rescue', 'reorder', 'conflict', 'unknown'):
        mask = masks[key].to(device=scores.device, dtype=torch.bool)
        weight = float(weights.get(key, 1.0))
        if weight > 0.0 and bool(mask.any()):
            pieces.append(loss_fn(mask))
            active_weights.append(weight)
    if not pieces:
        return zero_like_loss(scores)
    total = sum(piece * weight for piece, weight in zip(pieces, active_weights))
    return total / max(sum(active_weights), 1.0e-6)


def parse_csv_set(spec: str) -> set[str]:
    return {
        part.strip()
        for part in str(spec or '').split(',')
        if part.strip()
    }


def parse_colon_float_map(spec: str) -> dict[str, float]:
    output: dict[str, float] = {}
    for part in str(spec or '').split(','):
        item = part.strip()
        if not item:
            continue
        key, sep, raw_value = item.partition(':')
        if not sep:
            raise ValueError(f'expected key:value item, got {item!r}')
        output[key.strip()] = float(raw_value.strip())
    return output


def parse_atom_id_list(spec: str) -> list[int]:
    output: list[int] = []
    seen: set[int] = set()
    for raw_part in str(spec or '').replace('\n', ',').replace('\t', ',').split(','):
        part = raw_part.strip()
        if not part:
            continue
        for token in part.split():
            atom_id = int(token.strip())
            if atom_id < 0:
                raise ValueError(f'atom id must be non-negative, got {atom_id}')
            if atom_id not in seen:
                seen.add(atom_id)
                output.append(atom_id)
    return output


def load_atom_ids_from_summary(path: Path, mask_set: str) -> list[int]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(payload, list):
        return parse_atom_id_list(','.join(str(value) for value in payload))
    if not isinstance(payload, dict):
        raise ValueError(f'unsupported atom dropout summary format: {path}')
    if 'mask_sets' in payload:
        mask_sets = payload['mask_sets']
        if not isinstance(mask_sets, dict):
            raise ValueError(f'mask_sets is not a dict in {path}')
        key = str(mask_set)
        if key not in mask_sets:
            available = ','.join(sorted(str(name) for name in mask_sets))
            raise ValueError(f'mask set {key!r} not found in {path}; available={available}')
        return parse_atom_id_list(','.join(str(value) for value in mask_sets[key]))
    for key in ('atom_ids', 'ids'):
        if key in payload:
            value = payload[key]
            if not isinstance(value, list):
                raise ValueError(f'{key} is not a list in {path}')
            return parse_atom_id_list(','.join(str(item) for item in value))
    raise ValueError(f'cannot find atom ids in {path}')


def resolve_atom_dropout_ids(args: argparse.Namespace) -> list[int]:
    atom_ids: list[int] = []
    seen: set[int] = set()
    sources: list[list[int]] = []
    if str(args.atom_dropout_ids or '').strip():
        sources.append(parse_atom_id_list(str(args.atom_dropout_ids)))
    if args.atom_dropout_summary is not None:
        sources.append(
            load_atom_ids_from_summary(
                Path(args.atom_dropout_summary),
                str(args.atom_dropout_mask_set),
            ),
        )
    for source in sources:
        for atom_id in source:
            if atom_id not in seen:
                seen.add(atom_id)
                atom_ids.append(atom_id)
    return atom_ids


def values_in_set_mask(
    values: Sequence[str],
    allowed: set[str],
    *,
    device: torch.device,
) -> torch.Tensor:
    if not allowed:
        return torch.ones(len(values), dtype=torch.bool, device=device)
    return torch.tensor(
        [str(value) in allowed for value in values],
        dtype=torch.bool,
        device=device,
    )


def values_not_in_set_mask(
    values: Sequence[str],
    blocked: set[str],
    *,
    device: torch.device,
) -> torch.Tensor:
    if not blocked:
        return torch.ones(len(values), dtype=torch.bool, device=device)
    return torch.tensor(
        [str(value) not in blocked for value in values],
        dtype=torch.bool,
        device=device,
    )


def atom_dropout_row_mask(
    bank: CandidateBank,
    rows: torch.Tensor,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    row_ids = [int(row) for row in rows.detach().cpu().tolist()]
    actions = [str(bank.action_semantics[index]) for index in row_ids]
    label_sources = [str(bank.label_sources[index]) for index in row_ids]
    positive_positions = [str(bank.positive_position_buckets[index]) for index in row_ids]
    source_families = [str(bank.source_families[index]) for index in row_ids]
    return (
        values_in_set_mask(
            actions,
            parse_csv_set(str(args.atom_dropout_actions)),
            device=device,
        )
        & values_in_set_mask(
            label_sources,
            parse_csv_set(str(args.atom_dropout_label_sources)),
            device=device,
        )
        & values_in_set_mask(
            positive_positions,
            parse_csv_set(str(args.atom_dropout_positive_positions)),
            device=device,
        )
        & values_not_in_set_mask(
            positive_positions,
            parse_csv_set(str(args.atom_dropout_skip_positive_positions)),
            device=device,
        )
        & values_in_set_mask(
            source_families,
            parse_csv_set(str(args.atom_dropout_source_families)),
            device=device,
        )
    )


def apply_atom_dropout(
    *,
    query_z: torch.Tensor,
    doc_z: torch.Tensor,
    bank: CandidateBank,
    rows: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    prob = float(args.atom_dropout_prob)
    resolved = [int(value) for value in getattr(args, 'atom_dropout_resolved_ids', [])]
    stats = {
        'atom_dropout_eligible_fraction': query_z.new_tensor(0.0),
        'atom_dropout_active_fraction': query_z.new_tensor(0.0),
        'atom_dropout_id_count': query_z.new_tensor(float(len(resolved))),
        'atom_dropout_mask_fraction': query_z.new_tensor(0.0),
    }
    if prob <= 0.0 or not resolved:
        return query_z, doc_z, stats
    if prob > 1.0:
        raise ValueError(f'atom_dropout_prob must be <= 1.0, got {prob}')

    feature_dim = int(query_z.shape[-1])
    valid_ids = sorted({atom_id for atom_id in resolved if 0 <= atom_id < feature_dim})
    if not valid_ids:
        return query_z, doc_z, stats

    row_mask = atom_dropout_row_mask(bank, rows, args=args, device=device)
    stats['atom_dropout_eligible_row_mask'] = row_mask
    stats['atom_dropout_eligible_fraction'] = row_mask.float().mean()
    if not bool(row_mask.any()):
        return query_z, doc_z, stats

    atom_mask = torch.zeros(feature_dim, dtype=torch.bool, device=query_z.device)
    atom_mask[torch.tensor(valid_ids, dtype=torch.long, device=query_z.device)] = True
    base_mask = row_mask.to(device=query_z.device).unsqueeze(-1) & atom_mask.unsqueeze(0)
    if str(args.atom_dropout_granularity) == 'row':
        random_rows = torch.rand(query_z.shape[0], device=query_z.device) < prob
        drop_mask = base_mask & random_rows.unsqueeze(-1)
    else:
        drop_mask = base_mask & (torch.rand_like(query_z.float()) < prob)
    stats['atom_dropout_active_fraction'] = (
        drop_mask.any(dim=-1).float().mean()
    )
    stats['atom_dropout_active_row_mask'] = drop_mask.any(dim=-1)
    stats['atom_dropout_mask_fraction'] = drop_mask.float().mean()
    if not bool(drop_mask.any()):
        return query_z, doc_z, stats

    scope = str(args.atom_dropout_scope)
    if scope in {'query', 'both'}:
        query_z = query_z.masked_fill(drop_mask, 0.0)
    if scope in {'doc', 'both'}:
        doc_mask = drop_mask.unsqueeze(1).expand(-1, doc_z.shape[1], -1)
        doc_z = doc_z.masked_fill(doc_mask, 0.0)
    return query_z, doc_z, stats


def atom_consistency_enabled(args: argparse.Namespace) -> bool:
    return (
        float(args.loss_atom_consistency_kl) > 0.0
        or float(args.loss_atom_consistency_delta_l1) > 0.0
        or float(args.loss_atom_consistency_top1) > 0.0
    )


def atom_consistency_kl_loss(
    scores: torch.Tensor,
    clean_scores: torch.Tensor,
    row_mask: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    row_mask = row_mask.to(device=scores.device, dtype=torch.bool)
    if not bool(row_mask.any()):
        return zero_like_loss(scores)
    temp = max(float(temperature), 1.0e-6)
    student_logp = F.log_softmax(scores[row_mask].float() / temp, dim=-1)
    clean_prob = F.softmax(clean_scores[row_mask].float().detach() / temp, dim=-1)
    return F.kl_div(student_logp, clean_prob, reduction='batchmean') * (temp * temp)


def atom_consistency_delta_l1_loss(
    scores: torch.Tensor,
    clean_scores: torch.Tensor,
    row_mask: torch.Tensor,
) -> torch.Tensor:
    row_mask = row_mask.to(device=scores.device, dtype=torch.bool)
    if not bool(row_mask.any()):
        return zero_like_loss(scores)
    return (scores[row_mask].float() - clean_scores[row_mask].float().detach()).abs().mean()


def atom_consistency_top1_loss(
    scores: torch.Tensor,
    clean_scores: torch.Tensor,
    labels: torch.Tensor,
    row_mask: torch.Tensor,
    *,
    margin: float,
    top_negatives: int,
) -> torch.Tensor:
    scores = scores.float()
    clean_scores = clean_scores.float().detach()
    labels = labels.to(device=scores.device, dtype=torch.bool)
    row_mask = row_mask.to(device=scores.device, dtype=torch.bool)
    clean_top = clean_scores.argmax(dim=-1)
    clean_top_positive = labels.gather(dim=-1, index=clean_top.unsqueeze(-1)).squeeze(-1)
    valid = row_mask & clean_top_positive
    if not bool(valid.any()):
        return zero_like_loss(scores)
    valid_scores = scores[valid]
    valid_top = clean_top[valid]
    anchor = valid_scores.gather(dim=-1, index=valid_top.unsqueeze(-1)).squeeze(-1)
    other_scores = valid_scores.masked_fill(
        F.one_hot(valid_top, num_classes=scores.shape[-1]).to(dtype=torch.bool),
        -1.0e9,
    )
    k = min(max(1, int(top_negatives)), int(scores.shape[-1]) - 1)
    hard = other_scores.topk(k=k, dim=-1).values
    return F.softplus(hard + float(margin) - anchor.unsqueeze(-1)).mean()


def guarded_qrel_row_weights(
    bank: CandidateBank,
    rows: torch.Tensor,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    row_ids = [int(row) for row in rows.detach().cpu().tolist()]
    actions = [str(bank.action_semantics[index]) for index in row_ids]
    label_sources = [str(bank.label_sources[index]) for index in row_ids]
    positive_positions = [str(bank.positive_position_buckets[index]) for index in row_ids]
    source_families = [str(bank.source_families[index]) for index in row_ids]

    selected = (
        values_in_set_mask(
            actions,
            parse_csv_set(str(args.guarded_qrel_actions)),
            device=device,
        )
        & values_in_set_mask(
            label_sources,
            parse_csv_set(str(args.guarded_qrel_label_sources)),
            device=device,
        )
        & values_in_set_mask(
            positive_positions,
            parse_csv_set(str(args.guarded_qrel_positive_positions)),
            device=device,
        )
        & values_in_set_mask(
            source_families,
            parse_csv_set(str(args.guarded_qrel_source_families)),
            device=device,
        )
    )
    label_weights = parse_colon_float_map(str(args.guarded_qrel_label_source_weights))
    weights = torch.tensor(
        [
            float(label_weights.get(label_source, 1.0))
            for label_source in label_sources
        ],
        dtype=torch.float32,
        device=device,
    )
    weights = weights * bank.row_weights[rows].to(device=device, dtype=torch.float32)
    weights = weights.masked_fill(~selected, 0.0)
    return weights.clamp_min(0.0)


def guarded_qrel_pairwise_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    row_weights: torch.Tensor,
    *,
    top_negatives: int,
    margin: float,
) -> torch.Tensor:
    scores = scores.float()
    relevant = labels.to(dtype=torch.bool, device=scores.device)
    weights = row_weights.to(device=scores.device, dtype=scores.dtype).clamp_min(0.0)
    negative = ~relevant
    valid = relevant.any(dim=-1) & negative.any(dim=-1) & (weights > 0.0)
    if not bool(valid.any()):
        return zero_like_loss(scores)

    valid_scores = scores[valid]
    valid_relevant = relevant[valid]
    valid_weights = weights[valid]
    positive_scores = valid_scores.masked_fill(~valid_relevant, -1.0e9)
    negative_scores = valid_scores.masked_fill(valid_relevant, -1.0e9)
    positive_anchor = torch.logsumexp(positive_scores, dim=-1)
    k = min(max(1, int(top_negatives)), valid_scores.size(-1))
    hard_negative_scores = negative_scores.topk(k=k, dim=-1).values
    row_losses = F.softplus(
        hard_negative_scores
        - positive_anchor.unsqueeze(-1)
        + float(margin),
    ).mean(dim=-1)
    return (row_losses * valid_weights).sum() / valid_weights.sum().clamp_min(1.0e-6)


def noop_top1_preservation_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    base_scores: torch.Tensor,
    noop_mask: torch.Tensor,
    *,
    margin: float,
    top_negatives: int,
) -> torch.Tensor:
    scores = scores.float()
    labels = labels.to(device=scores.device, dtype=torch.bool)
    base_scores = base_scores.to(device=scores.device, dtype=scores.dtype).detach()
    noop_mask = noop_mask.to(device=scores.device, dtype=torch.bool)
    base_top = base_scores.argmax(dim=-1)
    base_top_positive = labels.gather(dim=-1, index=base_top.unsqueeze(-1)).squeeze(-1)
    valid = noop_mask & base_top_positive
    if not bool(valid.any()):
        return zero_like_loss(scores)

    valid_scores = scores[valid]
    valid_top = base_top[valid]
    anchor = valid_scores.gather(dim=-1, index=valid_top.unsqueeze(-1)).squeeze(-1)
    other_scores = valid_scores.masked_fill(
        F.one_hot(valid_top, num_classes=scores.shape[-1]).to(dtype=torch.bool),
        -1.0e9,
    )
    k = min(max(1, int(top_negatives)), int(scores.shape[-1]) - 1)
    hard = other_scores.topk(k=k, dim=-1).values
    return F.softplus(hard + float(margin) - anchor.unsqueeze(-1)).mean()


def noop_delta_l1_loss(delta: torch.Tensor, noop_mask: torch.Tensor) -> torch.Tensor:
    noop_mask = noop_mask.to(device=delta.device, dtype=torch.bool)
    if not bool(noop_mask.any()):
        return zero_like_loss(delta)
    return delta.float()[noop_mask].abs().mean()


class AtomSlateTransformer(nn.Module):
    def __init__(
        self,
        *,
        n_features: int,
        atom_dim: int,
        pool_topk: int,
        d_model: int,
        layers: int,
        heads: int,
        ffn_dim: int,
        dropout: float,
        base_bm25_weight: float,
        delta_activation: str = 'linear',
        delta_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.atom_dim = int(atom_dim)
        self.pool_topk = int(pool_topk)
        self.base_bm25_weight = float(base_bm25_weight)
        self.delta_activation = str(delta_activation)
        self.delta_scale = float(delta_scale)
        self.atom_embedding = nn.Embedding(self.n_features, self.atom_dim)
        pooled_dim = 3 * 2 * self.atom_dim
        scalar_dim = len(SCALAR_FEATURE_NAMES)
        self.candidate_encoder = nn.Sequential(
            nn.LayerNorm(pooled_dim + scalar_dim),
            nn.Linear(pooled_dim + scalar_dim, int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_model), int(d_model)),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(heads),
            dim_feedforward=int(ffn_dim),
            dropout=float(dropout),
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=int(layers),
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(int(d_model)),
            nn.Linear(int(d_model), 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.atom_embedding.weight, mean=0.0, std=0.02)
        last = self.score_head[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def pool_atoms(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float().clamp_min(0.0)
        original_shape = z.shape[:-1]
        flat = z.reshape(-1, z.shape[-1])
        k = min(max(1, self.pool_topk), int(flat.shape[-1]))
        values, indices = flat.topk(k=k, dim=-1)
        present = values > 0.0
        weights = values / values.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        embeddings = self.atom_embedding(indices)
        mean_pool = (embeddings * weights.unsqueeze(-1)).sum(dim=-2)
        masked_embeddings = embeddings.masked_fill(~present.unsqueeze(-1), -1.0e4)
        max_pool = masked_embeddings.max(dim=-2).values
        max_pool = torch.where(
            present.any(dim=-1, keepdim=True),
            max_pool,
            torch.zeros_like(max_pool),
        )
        return torch.cat([mean_pool, max_pool], dim=-1).reshape(
            *original_shape,
            2 * self.atom_dim,
        )

    def scalar_features(
        self,
        *,
        query_z: torch.Tensor,
        doc_z: torch.Tensor,
        atom_scores: torch.Tensor,
        bm25_scores: torch.Tensor,
    ) -> torch.Tensor:
        query_present = query_z > 0.0
        doc_present = doc_z > 0.0
        query_l0 = query_present.float().sum(dim=-1).clamp_min(1.0)
        overlap = doc_present & query_present.unsqueeze(1)
        overlap_count = overlap.float().sum(dim=-1)
        overlap_frac = overlap_count / query_l0.unsqueeze(-1)
        query_mask = query_present.unsqueeze(1).to(dtype=doc_z.dtype)
        overlap_mass = (doc_z.float() * query_mask).sum(dim=-1)
        product_mass = (doc_z.float() * query_z.float().unsqueeze(1)).sum(dim=-1)
        doc_l1 = doc_z.float().sum(dim=-1)
        doc_l0 = doc_present.float().sum(dim=-1)
        doc_max = doc_z.float().amax(dim=-1)

        batch, candidates = atom_scores.shape
        rank = torch.arange(
            candidates,
            dtype=torch.float32,
            device=atom_scores.device,
        ).unsqueeze(0).expand(batch, -1)
        original_rank_norm = 1.0 - rank / max(1.0, float(candidates - 1))
        reciprocal_rank = 1.0 / (rank + 1.0)
        log_rank = 1.0 / torch.log2(rank + 2.0)
        scalar_map = {
            'atom_score_norm': row_minmax(atom_scores),
            'bm25_norm': row_minmax(bm25_scores),
            'atom_minus_bm25': row_minmax(atom_scores) - row_minmax(bm25_scores),
            'original_rank_norm': original_rank_norm,
            'original_recip_rank': reciprocal_rank,
            'original_log_rank': log_rank,
            'overlap_frac': overlap_frac,
            'overlap_mass_norm': row_minmax(overlap_mass),
            'product_mass_norm': row_minmax(product_mass),
            'doc_l1_norm': row_minmax(doc_l1),
            'doc_l0_norm': row_minmax(doc_l0),
            'doc_max_norm': row_minmax(doc_max),
        }
        return torch.stack(
            [scalar_map[name] for name in SCALAR_FEATURE_NAMES],
            dim=-1,
        )

    def forward(
        self,
        *,
        query_z: torch.Tensor,
        doc_z: torch.Tensor,
        atom_scores: torch.Tensor,
        bm25_scores: torch.Tensor,
        scalar_ablation: str | None = None,
        scalar_dropout: str | None = None,
        scalar_dropout_prob: float = 0.0,
        scalar_query_z: torch.Tensor | None = None,
        scalar_doc_z: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        scalar_query_z = query_z if scalar_query_z is None else scalar_query_z
        scalar_doc_z = doc_z if scalar_doc_z is None else scalar_doc_z
        doc_pool = self.pool_atoms(doc_z)
        overlap_z = doc_z * (query_z > 0.0).to(dtype=doc_z.dtype).unsqueeze(1)
        product_z = doc_z * query_z.unsqueeze(1)
        overlap_pool = self.pool_atoms(overlap_z)
        product_pool = self.pool_atoms(product_z)
        scalar = self.scalar_features(
            query_z=scalar_query_z,
            doc_z=scalar_doc_z,
            atom_scores=atom_scores,
            bm25_scores=bm25_scores,
        )
        ablated = scalar_ablation_indices(scalar_ablation)
        if ablated:
            scalar = scalar.clone()
            scalar[..., ablated] = 0.0
        dropout_indices = scalar_ablation_indices(scalar_dropout)
        scalar_dropout_active_fraction = scalar.new_tensor(0.0)
        scalar_dropout_feature_count = scalar.new_tensor(float(len(dropout_indices)))
        if self.training and float(scalar_dropout_prob) > 0.0 and dropout_indices:
            scalar = scalar.clone()
            row_mask = (
                torch.rand(
                    (scalar.shape[0], 1, 1),
                    dtype=torch.float32,
                    device=scalar.device,
                )
                < float(scalar_dropout_prob)
            )
            selected = scalar[..., dropout_indices]
            scalar[..., dropout_indices] = selected.masked_fill(
                row_mask.expand_as(selected),
                0.0,
            )
            scalar_dropout_active_fraction = row_mask.float().mean()
        candidate_input = torch.cat(
            [doc_pool, overlap_pool, product_pool, scalar],
            dim=-1,
        )
        encoded = self.candidate_encoder(candidate_input)
        slate = self.transformer(encoded)
        raw_delta = self.score_head(slate).squeeze(-1)
        if self.delta_activation == 'tanh':
            delta = self.delta_scale * torch.tanh(raw_delta)
        else:
            delta = self.delta_scale * raw_delta
        base = row_minmax(atom_scores) + self.base_bm25_weight * row_minmax(bm25_scores)
        return {
            'base_scores': base,
            'delta': delta,
            'final_scores': base + delta,
            'raw_delta': raw_delta,
            'scalar_features': scalar,
            'scalar_dropout_active_fraction': scalar_dropout_active_fraction,
            'scalar_dropout_feature_count': scalar_dropout_feature_count,
        }


def score_batch(
    *,
    head: AtomSlateTransformer,
    retriever: nn.Module,
    bank: CandidateBank,
    rows: torch.Tensor,
    device: torch.device,
    scalar_ablation: str | None = None,
    args: argparse.Namespace | None = None,
    atom_dropout: bool = False,
) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        out = retriever(
            query_emb=bank.query_embeddings[rows].to(device),
            doc_embs=bank.doc_embeddings[rows].to(device),
            feature_mode='hard',
            retrieval_mode='hard',
        )
        query_z = out.query.z.detach().float()
        doc_z = out.docs.z.detach().float()
        atom_scores = out.scores.detach().float()
    scalar_query_z = query_z
    scalar_doc_z = doc_z
    scalar_dropout = 'none'
    scalar_dropout_prob = 0.0
    if args is not None and head.training:
        scalar_dropout = str(args.scalar_dropout)
        scalar_dropout_prob = float(args.scalar_dropout_prob)
    clean_payload: dict[str, torch.Tensor] | None = None
    if atom_dropout and args is not None and atom_consistency_enabled(args):
        clean_payload = head(
            query_z=query_z,
            doc_z=doc_z,
            atom_scores=atom_scores,
            bm25_scores=bank.bm25_scores[rows].to(device),
            scalar_ablation=scalar_ablation,
            scalar_dropout=scalar_dropout,
            scalar_dropout_prob=scalar_dropout_prob,
            scalar_query_z=scalar_query_z,
            scalar_doc_z=scalar_doc_z,
        )
    atom_dropout_stats: dict[str, torch.Tensor] = {}
    if atom_dropout:
        if args is None:
            raise ValueError('atom_dropout requires args')
        query_z, doc_z, atom_dropout_stats = apply_atom_dropout(
            query_z=query_z,
            doc_z=doc_z,
            bank=bank,
            rows=rows,
            args=args,
            device=device,
        )
    dropout_payload = head(
        query_z=query_z,
        doc_z=doc_z,
        atom_scores=atom_scores,
        bm25_scores=bank.bm25_scores[rows].to(device),
        scalar_ablation=scalar_ablation,
        scalar_dropout=scalar_dropout,
        scalar_dropout_prob=scalar_dropout_prob,
        scalar_query_z=scalar_query_z,
        scalar_doc_z=scalar_doc_z,
    )
    if clean_payload is not None:
        payload = clean_payload
        payload['atom_scores'] = atom_scores
        payload['drop_final_scores'] = dropout_payload['final_scores']
        payload['drop_delta'] = dropout_payload['delta']
        payload['clean_final_scores'] = clean_payload['final_scores'].detach()
        payload['clean_delta'] = clean_payload['delta'].detach()
    else:
        payload = dropout_payload
        payload['atom_scores'] = atom_scores
    payload.update(atom_dropout_stats)
    return payload


def evaluate_baselines(
    bank: CandidateBank,
    rows: torch.Tensor,
) -> dict[str, dict[str, float]]:
    labels = bank.labels[rows]
    graded_labels = bank.graded_labels[rows]
    original = -torch.arange(
        bank.labels.shape[1],
        dtype=torch.float32,
    ).unsqueeze(0).expand(rows.numel(), -1)
    return {
        'qwen4_teacher': rank_metrics_with_ndcg(
            bank.dense_scores[rows],
            labels,
            graded_labels,
        ),
        'bm25': rank_metrics_with_ndcg(bank.bm25_scores[rows], labels, graded_labels),
        'original': rank_metrics_with_ndcg(original, labels, graded_labels),
    }


def evaluate_head(
    *,
    head: AtomSlateTransformer,
    retriever: nn.Module,
    bank: CandidateBank,
    rows: torch.Tensor,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str | None = None,
) -> dict[str, dict[str, float]]:
    head.eval()
    final_chunks: list[torch.Tensor] = []
    base_chunks: list[torch.Tensor] = []
    atom_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), int(batch_size)):
            batch_rows = rows[start: start + int(batch_size)]
            payload = score_batch(
                head=head,
                retriever=retriever,
                bank=bank,
                rows=batch_rows,
                device=device,
                scalar_ablation=scalar_ablation,
            )
            final_chunks.append(payload['final_scores'].detach().cpu())
            base_chunks.append(payload['base_scores'].detach().cpu())
            atom_chunks.append(payload['atom_scores'].detach().cpu())
    labels = bank.labels[rows]
    graded_labels = bank.graded_labels[rows]
    return {
        'head_model': rank_metrics_with_ndcg(
            torch.cat(final_chunks, dim=0),
            labels,
            graded_labels,
        ),
        'base_score': rank_metrics_with_ndcg(
            torch.cat(base_chunks, dim=0),
            labels,
            graded_labels,
        ),
        'm6e_atom': rank_metrics_with_ndcg(
            torch.cat(atom_chunks, dim=0),
            labels,
            graded_labels,
        ),
        **evaluate_baselines(bank, rows),
    }


def evaluate_all_groups(
    *,
    head: AtomSlateTransformer,
    retriever: nn.Module,
    bank: CandidateBank,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str | None = None,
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
                scalar_ablation=scalar_ablation,
            ),
            'rows': int(rows.numel()),
        }
    return output


def parse_selection_group_prefixes(spec: str) -> tuple[str, ...]:
    prefixes = tuple(
        part.strip()
        for part in str(spec or '').split(',')
        if part.strip()
    )
    return prefixes or ('family:',)


def group_metric_value(
    group: dict[str, Any],
    *,
    group_name: str,
    label: str,
    metric: str,
) -> float:
    if label not in group:
        raise KeyError(
            f'selection label not found in eval group {group_name}: {label}',
        )
    selected = group[label]
    if metric not in selected:
        raise KeyError(
            f'selection metric not found in {group_name}.{label}: {metric}',
        )
    return float(selected[metric])


def selection_candidate_groups(
    metrics: dict[str, Any],
    *,
    prefixes: tuple[str, ...],
    min_group_rows: int,
) -> list[tuple[str, dict[str, Any]]]:
    output: list[tuple[str, dict[str, Any]]] = []
    for group_name, group in metrics.items():
        if not any(group_name.startswith(prefix) for prefix in prefixes):
            continue
        if int(group.get('rows') or 0) < int(min_group_rows):
            continue
        output.append((group_name, group))
    return output


def selection_metric_details(
    metrics: dict[str, Any],
    *,
    label: str,
    metric: str,
    aggregate: str,
    min_group_rows: int,
    group_prefixes: str,
    baseline_label: str,
) -> dict[str, Any]:
    if aggregate == 'all':
        value = group_metric_value(
            metrics['all'],
            group_name='all',
            label=label,
            metric=metric,
        )
        return {
            'metric': float(value),
            'group_count': 1,
            'group_values': {'all': float(value)},
            'worst_group': 'all',
            'baseline_label': None,
        }

    prefixes = (
        ('family:',)
        if aggregate == 'source_family_macro'
        else parse_selection_group_prefixes(group_prefixes)
    )
    groups = selection_candidate_groups(
        metrics,
        prefixes=prefixes,
        min_group_rows=int(min_group_rows),
    )
    if not groups:
        raise KeyError(
            f'no eval groups available for selection aggregate={aggregate} '
            f'prefixes={",".join(prefixes)} min_group_rows={min_group_rows}',
        )

    values: dict[str, float] = {}
    for group_name, group in groups:
        head_value = group_metric_value(
            group,
            group_name=group_name,
            label=label,
            metric=metric,
        )
        if aggregate == 'worst_group_delta':
            baseline_value = group_metric_value(
                group,
                group_name=group_name,
                label=baseline_label,
                metric=metric,
            )
            values[group_name] = float(head_value - baseline_value)
        else:
            values[group_name] = float(head_value)

    worst_group, worst_value = min(values.items(), key=lambda item: item[1])
    if aggregate == 'source_family_macro':
        selected_value = sum(values.values()) / len(values)
    elif aggregate in {'group_min', 'worst_group_delta'}:
        selected_value = worst_value
    else:
        raise ValueError(f'unsupported selection aggregate: {aggregate}')

    return {
        'metric': float(selected_value),
        'group_count': len(values),
        'group_values': dict(sorted(values.items())),
        'worst_group': worst_group,
        'baseline_label': baseline_label if aggregate == 'worst_group_delta' else None,
    }


def combine_selection_metric_details(
    details_by_bank: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not details_by_bank:
        raise ValueError('selection details cannot be empty')
    if len(details_by_bank) == 1:
        return next(iter(details_by_bank.values()))

    bank_metrics: dict[str, float] = {}
    bank_worst_groups: dict[str, str] = {}
    bank_group_counts: dict[str, int] = {}
    group_values: dict[str, float] = {}
    baseline_label: str | None = None
    for bank_name, details in details_by_bank.items():
        bank_metrics[bank_name] = float(details['metric'])
        bank_worst_groups[bank_name] = str(details['worst_group'])
        bank_group_counts[bank_name] = int(details['group_count'])
        if details.get('baseline_label') is not None:
            baseline_label = str(details['baseline_label'])
        for group_name, value in details['group_values'].items():
            group_values[f'{bank_name}:{group_name}'] = float(value)

    worst_bank, worst_metric = min(bank_metrics.items(), key=lambda item: item[1])
    return {
        'metric': float(worst_metric),
        'group_count': sum(bank_group_counts.values()),
        'group_values': dict(sorted(group_values.items())),
        'worst_group': f'{worst_bank}:{bank_worst_groups[worst_bank]}',
        'baseline_label': baseline_label,
        'bank_metrics': dict(sorted(bank_metrics.items())),
        'bank_worst_groups': dict(sorted(bank_worst_groups.items())),
        'bank_group_counts': dict(sorted(bank_group_counts.items())),
    }


def selection_metric(
    metrics: dict[str, Any],
    *,
    label: str,
    metric: str,
    aggregate: str,
    min_group_rows: int,
    group_prefixes: str,
    baseline_label: str,
) -> float:
    return float(
        selection_metric_details(
            metrics,
            label=label,
            metric=metric,
            aggregate=aggregate,
            min_group_rows=min_group_rows,
            group_prefixes=group_prefixes,
            baseline_label=baseline_label,
        )['metric'],
    )


def selection_group_count(
    metrics: dict[str, Any],
    *,
    aggregate: str,
    min_group_rows: int,
    group_prefixes: str,
) -> int:
    if aggregate == 'all':
        return 1
    prefixes = (
        ('family:',)
        if aggregate == 'source_family_macro'
        else parse_selection_group_prefixes(group_prefixes)
    )
    return sum(
        1
        for group_name, group in metrics.items()
        if any(group_name.startswith(prefix) for prefix in prefixes)
        and int(group.get('rows') or 0) >= int(min_group_rows)
    )


def selection_metric_lookup(metrics: dict[str, Any], *, label: str, metric: str) -> float:
    group = metrics['all']
    selected = group[label]
    if metric not in selected:
        raise KeyError(f'selection metric not found in {label}: {metric}')
    return float(selected[metric])


def save_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    head: AtomSlateTransformer,
    event: dict[str, Any],
    train: CandidateBank,
    eval_bank: CandidateBank,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'kind': 'rankstage_l2_atom_transformer_reranker',
            'schema_version': 1,
            'run_name': str(args.run_name),
            'head_state': head.state_dict(),
            'scalar_feature_names': list(SCALAR_FEATURE_NAMES),
            'architecture': {
                'atom_dim': int(args.atom_dim),
                'base_bm25_weight': float(args.base_bm25_weight),
                'd_model': int(args.d_model),
                'delta_activation': str(args.delta_activation),
                'delta_scale': float(args.delta_scale),
                'dropout': float(args.dropout),
                'n_features': int(args.n_features),
                'pool_topk': int(args.pool_topk),
                'transformer_ffn': int(args.transformer_ffn),
                'transformer_heads': int(args.transformer_heads),
                'transformer_layers': int(args.transformer_layers),
            },
            'config': {
                **vars(args),
                'train_root': str(args.train_root),
                'eval_root': str(args.eval_root),
                'selection_eval_root': [
                    str(path)
                    for path in args.selection_eval_root
                ],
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


def parse_sampling_weight_spec(spec: str) -> dict[str, float]:
    output: dict[str, float] = {}
    for raw_part in str(spec or '').split(','):
        part = raw_part.strip()
        if not part:
            continue
        if ':' not in part:
            raise ValueError(f'invalid sampling weight item: {part}')
        key, value = part.split(':', 1)
        weight = float(value)
        if weight > 0.0:
            output[key.strip()] = weight
    return output


def parse_sampling_group_fields(spec: str) -> tuple[str, ...]:
    fields = tuple(
        part.strip()
        for part in str(spec or '').split(',')
        if part.strip()
    )
    return fields or ('source_family', 'label_source', 'positive_position', 'action')


def sampling_group_value(bank: CandidateBank, row_index: int, field: str) -> str:
    if field == 'split':
        return str(bank.splits[row_index])
    if field == 'source_family':
        return str(bank.source_families[row_index])
    if field == 'row_category':
        return str(bank.row_categories[row_index])
    if field == 'label_source':
        return str(bank.label_sources[row_index])
    if field == 'positive_position':
        return str(bank.positive_position_buckets[row_index])
    if field == 'action':
        return str(bank.action_semantics[row_index])
    raise ValueError(f'unsupported group_balanced sampling field: {field}')


def sampling_group_key(bank: CandidateBank, row_index: int, fields: tuple[str, ...]) -> str:
    return '|'.join(
        f'{field}={sampling_group_value(bank, row_index, field)}'
        for field in fields
    )


def build_sampling_plan(
    *,
    bank: CandidateBank,
    rows: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, Any]:
    policy = str(args.sampling_policy)
    if policy == 'uniform':
        return {'policy': 'uniform'}

    if policy == 'positive_position_balanced':
        values = bank.positive_position_buckets
        requested_weights = parse_sampling_weight_spec(
            str(args.sampling_positive_position_weights),
        )
    elif policy == 'action_balanced':
        values = bank.action_semantics
        requested_weights = parse_sampling_weight_spec(str(args.sampling_action_weights))
    elif policy == 'group_balanced':
        fields = parse_sampling_group_fields(str(args.sampling_group_balanced_fields))
        groups: dict[str, list[int]] = {}
        for row in rows.tolist():
            row_index = int(row)
            key = sampling_group_key(bank, row_index, fields)
            groups.setdefault(key, []).append(row_index)
        tensor_groups = {
            key: torch.tensor(indices, dtype=torch.long)
            for key, indices in groups.items()
            if indices
        }
        return {
            'policy': policy,
            'fields': fields,
            'groups': tensor_groups,
            'weights': {key: 1.0 for key in tensor_groups},
        }
    else:
        raise ValueError(f'unknown sampling policy: {policy}')

    groups: dict[str, list[int]] = {}
    for row in rows.tolist():
        row_index = int(row)
        key = str(values[row_index])
        groups.setdefault(key, []).append(row_index)

    tensor_groups = {
        key: torch.tensor(indices, dtype=torch.long)
        for key, indices in groups.items()
        if indices
    }
    active_weights = {
        key: float(requested_weights.get(key, 1.0))
        for key in tensor_groups
    }
    if not active_weights or sum(active_weights.values()) <= 0.0:
        active_weights = {key: 1.0 for key in tensor_groups}
    return {
        'policy': policy,
        'groups': tensor_groups,
        'weights': active_weights,
    }


def sampling_plan_summary(plan: dict[str, Any]) -> dict[str, Any]:
    if str(plan.get('policy')) == 'uniform':
        return {'policy': 'uniform'}
    groups = plan.get('groups') or {}
    weights = plan.get('weights') or {}
    return {
        'policy': str(plan.get('policy')),
        'fields': list(plan.get('fields') or []),
        'group_rows': {
            str(key): int(value.numel())
            for key, value in sorted(groups.items())
        },
        'weights': {
            str(key): float(value)
            for key, value in sorted(weights.items())
        },
    }


def sample_positions(
    rows: torch.Tensor,
    batch_size: int,
    sampling_plan: dict[str, Any] | None = None,
) -> torch.Tensor:
    if sampling_plan is None or str(sampling_plan.get('policy')) == 'uniform':
        return rows[torch.randint(0, int(rows.numel()), (int(batch_size),))]

    groups: dict[str, torch.Tensor] = sampling_plan['groups']
    weights: dict[str, float] = sampling_plan['weights']
    keys = [key for key in sorted(groups) if groups[key].numel() > 0]
    if not keys:
        return rows[torch.randint(0, int(rows.numel()), (int(batch_size),))]
    chosen = random.choices(keys, weights=[weights.get(key, 1.0) for key in keys], k=int(batch_size))
    counts: dict[str, int] = {}
    for key in chosen:
        counts[key] = counts.get(key, 0) + 1
    chunks: list[torch.Tensor] = []
    for key, count in counts.items():
        group = groups[key]
        indices = torch.randint(0, int(group.numel()), (int(count),))
        chunks.append(group[indices])
    sampled = torch.cat(chunks, dim=0)
    return sampled[torch.randperm(int(sampled.numel()))]


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def atom_dropout_config_summary(args: argparse.Namespace) -> dict[str, Any]:
    resolved = [int(value) for value in getattr(args, 'atom_dropout_resolved_ids', [])]
    return {
        'enabled': bool(float(args.atom_dropout_prob) > 0.0 and resolved),
        'prob': float(args.atom_dropout_prob),
        'scope': str(args.atom_dropout_scope),
        'granularity': str(args.atom_dropout_granularity),
        'resolved_id_count': len(resolved),
        'resolved_ids_preview': resolved[:32],
        'ids_spec': str(args.atom_dropout_ids),
        'summary': None if args.atom_dropout_summary is None else str(args.atom_dropout_summary),
        'mask_set': str(args.atom_dropout_mask_set),
        'actions': str(args.atom_dropout_actions),
        'label_sources': str(args.atom_dropout_label_sources),
        'positive_positions': str(args.atom_dropout_positive_positions),
        'skip_positive_positions': str(args.atom_dropout_skip_positive_positions),
        'source_families': str(args.atom_dropout_source_families),
    }


def scalar_dropout_config_summary(args: argparse.Namespace) -> dict[str, Any]:
    indices = scalar_ablation_indices(str(args.scalar_dropout))
    names = [SCALAR_FEATURE_NAMES[index] for index in indices]
    return {
        'enabled': bool(float(args.scalar_dropout_prob) > 0.0 and indices),
        'prob': float(args.scalar_dropout_prob),
        'spec': str(args.scalar_dropout),
        'feature_names': names,
        'feature_count': int(len(indices)),
        'training_only': True,
        'granularity': 'row',
    }


def atom_consistency_config_summary(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'enabled': atom_consistency_enabled(args),
        'loss_kl': float(args.loss_atom_consistency_kl),
        'loss_delta_l1': float(args.loss_atom_consistency_delta_l1),
        'loss_top1': float(args.loss_atom_consistency_top1),
        'temperature': float(args.atom_consistency_temperature),
        'margin': float(args.atom_consistency_margin),
        'top_negatives': int(args.atom_consistency_top_negatives),
        'active_only': bool(args.atom_consistency_active_only),
    }


def compute_losses(
    *,
    payload: dict[str, torch.Tensor],
    bank: CandidateBank,
    rows: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    scores = payload['final_scores']
    atom_scores = payload['atom_scores']
    base_scores = payload['base_scores']
    delta = payload['delta']
    labels = bank.labels[rows].to(device)
    teacher_scores = bank.dense_scores[rows].to(device)
    bm25_scores = bank.bm25_scores[rows].to(device)
    row_weight = bank.row_weights[rows].to(device)
    guarded_qrel_weights = guarded_qrel_row_weights(
        bank,
        rows,
        args=args,
        device=device,
    )
    teacher_qrel_compatible_mask = top1_positive_mask(labels, teacher_scores.detach())
    teacher_row_mask = (
        teacher_qrel_compatible_mask
        if bool(args.teacher_loss_qrel_compatible_only)
        else torch.ones_like(teacher_qrel_compatible_mask, dtype=torch.bool)
    )
    noop_masks = select_noop_mask(
        labels=labels,
        atom_scores=atom_scores,
        base_scores=base_scores,
        teacher_scores=teacher_scores,
        explicit_preserve=bank.preserve_flags[rows].to(device),
        source=str(args.noop_mask_source),
    )
    noop_mask = noop_masks['selected']
    preserve_anchor = (
        base_scores.detach()
        if str(args.preserve_anchor) == 'base'
        else atom_scores.detach()
    )
    original_scores = -torch.arange(
        scores.shape[1],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0).expand_as(scores)
    if bool(args.action_aware_loss):
        action_masks = batch_action_masks(bank, rows, device=device)
        ce_weights = {
            'preserve': float(args.action_preserve_ce_weight),
            'rescue': float(args.action_rescue_ce_weight),
            'reorder': float(args.action_reorder_ce_weight),
            'conflict': float(args.action_conflict_ce_weight),
            'unknown': float(args.action_unknown_ce_weight),
        }
        teacher_weights = {
            'preserve': float(args.action_preserve_teacher_weight),
            'rescue': float(args.action_rescue_teacher_weight),
            'reorder': float(args.action_reorder_teacher_weight),
            'conflict': float(args.action_conflict_teacher_weight),
            'unknown': float(args.action_unknown_teacher_weight),
        }
        teacher_action_masks = {
            key: mask & teacher_row_mask
            for key, mask in action_masks.items()
        }
        multi_ce_loss = weighted_masked_loss(
            scores,
            action_masks,
            ce_weights,
            lambda mask: positive_weighted_multi_ce(
                scores[mask],
                labels[mask],
                row_weight[mask],
                temperature=float(args.ce_temperature),
            ),
        )
        teacher_kl_loss = weighted_masked_loss(
            scores,
            teacher_action_masks,
            teacher_weights,
            lambda mask: score_kl_distillation_loss(
                scores[mask],
                teacher_scores[mask],
                temperature=float(args.distill_temperature),
            ),
        )
        teacher_positive_ce = weighted_masked_loss(
            scores,
            teacher_action_masks,
            teacher_weights,
            lambda mask: teacher_positive_ce_loss(
                scores[mask],
                teacher_scores[mask],
                labels[mask],
                positive_k=int(args.teacher_positive_ce_k),
                temperature=float(args.teacher_positive_ce_temperature),
            ),
        )
        teacher_rank_loss = weighted_masked_loss(
            scores,
            teacher_action_masks,
            teacher_weights,
            lambda mask: teacher_rank_pairwise_loss(
                scores[mask],
                teacher_scores[mask],
                labels[mask],
                positive_k=int(args.teacher_rank_positive_k),
                negative_k=int(args.teacher_rank_negative_k),
                margin=float(args.teacher_rank_margin),
            ),
        )
    else:
        action_masks = {}
        ce_weights = {}
        teacher_weights = {}
        multi_ce_loss = positive_weighted_multi_ce(
            scores,
            labels,
            row_weight,
            temperature=float(args.ce_temperature),
        )
        def teacher_masked_loss(loss_fn: Any) -> torch.Tensor:
            if float(args.teacher_loss_noop_weight) >= 0.999:
                return masked_loss_or_zero(scores, teacher_row_mask, loss_fn)
            move_mask = (~noop_mask) & teacher_row_mask
            preserve_mask = noop_mask & teacher_row_mask
            pieces: list[torch.Tensor] = []
            weights: list[float] = []
            if bool(move_mask.any()):
                pieces.append(loss_fn(move_mask))
                weights.append(1.0)
            noop_weight = float(args.teacher_loss_noop_weight)
            if noop_weight > 0.0 and bool(preserve_mask.any()):
                pieces.append(loss_fn(preserve_mask))
                weights.append(noop_weight)
            if not pieces:
                return zero_like_loss(scores)
            total = sum(piece * weight for piece, weight in zip(pieces, weights))
            return total / max(sum(weights), 1.0e-6)

        teacher_kl_loss = (
            teacher_masked_loss(
                lambda mask: score_kl_distillation_loss(
                    scores[mask],
                    teacher_scores[mask],
                    temperature=float(args.distill_temperature),
                ),
            )
        )
        teacher_positive_ce = teacher_masked_loss(
            lambda mask: teacher_positive_ce_loss(
                scores[mask],
                teacher_scores[mask],
                labels[mask],
                positive_k=int(args.teacher_positive_ce_k),
                temperature=float(args.teacher_positive_ce_temperature),
            ),
        )
        teacher_rank_loss = (
            teacher_masked_loss(
                lambda mask: teacher_rank_pairwise_loss(
                    scores[mask],
                    teacher_scores[mask],
                    labels[mask],
                    positive_k=int(args.teacher_rank_positive_k),
                    negative_k=int(args.teacher_rank_negative_k),
                    margin=float(args.teacher_rank_margin),
                ),
            )
        )
    losses = {
        'multi_ce': multi_ce_loss,
        'teacher_kl': teacher_kl_loss,
        'teacher_positive_ce': teacher_positive_ce,
        'teacher_rank_pairwise': teacher_rank_loss,
        'qrel_pairwise': hard_negative_pairwise_loss(
            scores,
            labels,
            top_negatives=int(args.qrel_pairwise_top_negatives),
        ),
        'guarded_qrel_pairwise': guarded_qrel_pairwise_loss(
            scores,
            labels,
            guarded_qrel_weights,
            top_negatives=int(args.guarded_qrel_top_negatives),
            margin=float(args.guarded_qrel_margin),
        ),
        'm6e_noharm': bm25_noharm_pairwise_loss(
            scores,
            labels,
            atom_scores.detach(),
            min_positive_bm25=float(args.noharm_min_positive),
            margin=float(args.noharm_margin),
            top_negatives=int(args.noharm_top_negatives),
        ),
        'bm25_noharm': bm25_noharm_pairwise_loss(
            scores,
            labels,
            bm25_scores,
            min_positive_bm25=float(args.noharm_min_positive),
            margin=float(args.noharm_margin),
            top_negatives=int(args.noharm_top_negatives),
        ),
        'original_noharm': bm25_noharm_pairwise_loss(
            scores,
            labels,
            original_scores,
            min_positive_bm25=float(args.noharm_min_positive),
            margin=float(args.noharm_margin),
            top_negatives=int(args.noharm_top_negatives),
        ),
        'delta_l1': delta.float().abs().mean(),
        'noop_top1_preserve': noop_top1_preservation_loss(
            scores,
            labels,
            preserve_anchor,
            noop_mask,
            margin=float(args.noop_margin),
            top_negatives=int(args.noop_top_negatives),
        ),
        'noop_delta_l1': noop_delta_l1_loss(delta, noop_mask),
        'noop_fraction': noop_mask.float().mean(),
        'noop_current_fraction': noop_masks['current'].float().mean(),
        'noop_base_teacher_fraction': noop_masks['base_teacher'].float().mean(),
        'noop_explicit_fraction': noop_masks['explicit'].float().mean(),
        'teacher_qrel_compatible_fraction': teacher_qrel_compatible_mask.float().mean(),
        'teacher_loss_active_fraction': teacher_row_mask.float().mean(),
        'guarded_qrel_active_fraction': (guarded_qrel_weights > 0.0).float().mean(),
        'guarded_qrel_weight_mean': guarded_qrel_weights.float().mean(),
    }
    if 'drop_final_scores' in payload:
        if bool(args.atom_consistency_active_only) and 'atom_dropout_active_row_mask' in payload:
            consistency_mask = payload['atom_dropout_active_row_mask'].to(
                device=scores.device,
                dtype=torch.bool,
            )
        else:
            consistency_mask = atom_dropout_row_mask(
                bank,
                rows,
                args=args,
                device=device,
            )
        clean_scores = payload['clean_final_scores'].to(device=scores.device)
        drop_scores = payload['drop_final_scores'].to(device=scores.device)
        losses.update(
            {
                'atom_consistency_kl': atom_consistency_kl_loss(
                    drop_scores,
                    clean_scores,
                    consistency_mask,
                    temperature=float(args.atom_consistency_temperature),
                ),
                'atom_consistency_delta_l1': atom_consistency_delta_l1_loss(
                    drop_scores,
                    clean_scores,
                    consistency_mask,
                ),
                'atom_consistency_top1': atom_consistency_top1_loss(
                    drop_scores,
                    clean_scores,
                    labels,
                    consistency_mask,
                    margin=float(args.atom_consistency_margin),
                    top_negatives=int(args.atom_consistency_top_negatives),
                ),
                'atom_consistency_fraction': consistency_mask.float().mean(),
            },
        )
    else:
        losses.update(
            {
                'atom_consistency_kl': zero_like_loss(scores),
                'atom_consistency_delta_l1': zero_like_loss(scores),
                'atom_consistency_top1': zero_like_loss(scores),
                'atom_consistency_fraction': scores.new_tensor(0.0),
            },
        )
    for key in (
        'atom_dropout_eligible_fraction',
        'atom_dropout_active_fraction',
        'atom_dropout_id_count',
        'atom_dropout_mask_fraction',
        'scalar_dropout_active_fraction',
        'scalar_dropout_feature_count',
    ):
        if key in payload:
            losses[key] = payload[key].to(device=scores.device, dtype=scores.dtype)
    if bool(args.action_aware_loss):
        for key in ('preserve', 'rescue', 'reorder', 'conflict', 'unknown'):
            losses[f'action_{key}_fraction'] = action_masks[key].float().mean()
            losses[f'action_{key}_ce_weight'] = scores.new_tensor(float(ce_weights[key]))
            losses[f'action_{key}_teacher_weight'] = scores.new_tensor(
                float(teacher_weights[key]),
            )
    return losses


def weighted_total_loss(
    losses: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> torch.Tensor:
    weighted = {
        'multi_ce': float(args.loss_multi_ce),
        'teacher_kl': float(args.loss_teacher_kl),
        'teacher_positive_ce': float(args.loss_teacher_positive_ce),
        'teacher_rank_pairwise': float(args.loss_teacher_rank_pairwise),
        'm6e_noharm': float(args.loss_m6e_noharm),
        'bm25_noharm': float(args.loss_bm25_noharm),
        'original_noharm': float(args.loss_original_noharm),
        'delta_l1': float(args.loss_delta_l1),
        'noop_top1_preserve': float(args.loss_noop_top1_preserve),
        'noop_delta_l1': float(args.loss_noop_delta_l1),
        'qrel_pairwise': float(args.loss_qrel_pairwise),
        'guarded_qrel_pairwise': float(args.loss_guarded_qrel_pairwise),
        'atom_consistency_kl': float(args.loss_atom_consistency_kl),
        'atom_consistency_delta_l1': float(args.loss_atom_consistency_delta_l1),
        'atom_consistency_top1': float(args.loss_atom_consistency_top1),
    }
    total = next(iter(losses.values())) * 0.0
    for key, weight in weighted.items():
        if weight > 0.0:
            total = total + weight * losses[key]
    return total


def main() -> int:
    args = parse_args()
    scalar_ablation_indices(str(args.scalar_ablation))
    scalar_ablation_indices(str(args.scalar_dropout))
    if float(args.scalar_dropout_prob) < 0.0 or float(args.scalar_dropout_prob) > 1.0:
        raise ValueError(
            f'scalar_dropout_prob must be in [0, 1], got {args.scalar_dropout_prob}',
        )
    if float(args.atom_dropout_prob) < 0.0 or float(args.atom_dropout_prob) > 1.0:
        raise ValueError(
            f'atom_dropout_prob must be in [0, 1], got {args.atom_dropout_prob}',
        )
    args.atom_dropout_resolved_ids = resolve_atom_dropout_ids(args)
    if float(args.atom_dropout_prob) > 0.0 and not args.atom_dropout_resolved_ids:
        raise ValueError('atom dropout requested but no atom ids were resolved')
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    if int(args.n_features) <= 0:
        args.n_features = infer_n_features(args.init_checkpoint)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train = load_candidate_bank(
        args.train_root,
        name='train',
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_train_rows),
        seed=int(args.seed),
        materialize_doc_embeddings=not bool(args.indexed_doc_bank),
    )
    eval_bank = load_candidate_bank(
        args.eval_root,
        name='eval',
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_eval_rows),
        seed=int(args.seed) + 1,
        materialize_doc_embeddings=not bool(args.indexed_doc_bank),
    )
    selection_eval_banks: list[CandidateBank] = []
    seen_selection_roots = {args.eval_root.resolve(strict=False)}
    for index, path in enumerate(args.selection_eval_root):
        resolved = path.resolve(strict=False)
        if resolved in seen_selection_roots:
            continue
        seen_selection_roots.add(resolved)
        selection_eval_banks.append(
            load_candidate_bank(
                path,
                name=f'selection{index:02d}_{path.name}',
                candidate_k=int(args.candidate_k),
                max_rows=int(args.max_eval_rows),
                seed=int(args.seed) + 100 + index,
                materialize_doc_embeddings=not bool(args.indexed_doc_bank),
            ),
        )
    test_banks = [
        load_candidate_bank(
            path,
            name=f'test{index:02d}_{path.name}',
            candidate_k=int(args.candidate_k),
            max_rows=0,
            seed=int(args.seed) + 10 + index,
            materialize_doc_embeddings=not bool(args.indexed_doc_bank),
        )
        for index, path in enumerate(args.test_root)
    ]

    retriever = load_retriever(args.init_checkpoint, device=device)
    freeze_module(retriever)
    frozen_trainable = sum(int(parameter.requires_grad) for parameter in retriever.parameters())
    if frozen_trainable != 0:
        raise RuntimeError('retriever freeze failed; trainable parameters remain')

    head = AtomSlateTransformer(
        n_features=int(args.n_features),
        atom_dim=int(args.atom_dim),
        pool_topk=int(args.pool_topk),
        d_model=int(args.d_model),
        layers=int(args.transformer_layers),
        heads=int(args.transformer_heads),
        ffn_dim=int(args.transformer_ffn),
        dropout=float(args.dropout),
        base_bm25_weight=float(args.base_bm25_weight),
        delta_activation=str(args.delta_activation),
        delta_scale=float(args.delta_scale),
    ).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    train_rows = torch.arange(train.kept_rows, dtype=torch.long)
    sampling_plan = build_sampling_plan(bank=train, rows=train_rows, args=args)
    sampling_summary = sampling_plan_summary(sampling_plan)
    checkpoint_steps = {
        int(value)
        for value in str(args.save_checkpoint_steps).split(',')
        if value.strip()
    }
    events_path = args.output_dir / 'events.jsonl'
    best_path = args.output_dir / 'rankstage_l2_atom_transformer_best.pt'
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    saved_step_checkpoints: dict[str, str] = {}
    rollback_count = 0
    accepted_step = 0
    accepted_metric = -1.0
    accepted_head_state: dict[str, torch.Tensor] | None = None
    accepted_optimizer_state: dict[str, Any] | None = None

    def clone_head_state() -> dict[str, torch.Tensor]:
        return {
            key: value.detach().clone()
            for key, value in head.state_dict().items()
        }

    def clone_optimizer_state() -> dict[str, Any]:
        return copy.deepcopy(optimizer.state_dict())

    def emit_event(event: dict[str, Any]) -> None:
        with events_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(event, sort_keys=True) + '\n')
        print(json.dumps(event, sort_keys=True), flush=True)

    def emit_eval(
        step: int,
        loss_payload: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        nonlocal best_metric
        nonlocal best_event
        eval_groups = evaluate_all_groups(
            head=head,
            retriever=retriever,
            bank=eval_bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=str(args.scalar_ablation),
        )
        selection_details_by_bank = {
            'eval': selection_metric_details(
                eval_groups,
                label=str(args.selection_label),
                metric=str(args.selection_metric),
                aggregate=str(args.selection_aggregate),
                min_group_rows=int(args.selection_min_group_rows),
                group_prefixes=str(args.selection_group_prefixes),
                baseline_label=str(args.selection_baseline_label),
            ),
        }
        for bank in selection_eval_banks:
            bank_groups = evaluate_all_groups(
                head=head,
                retriever=retriever,
                bank=bank,
                batch_size=int(args.eval_batch_size),
                device=device,
                scalar_ablation=str(args.scalar_ablation),
            )
            selection_details_by_bank[bank.name] = selection_metric_details(
                bank_groups,
                label=str(args.selection_label),
                metric=str(args.selection_metric),
                aggregate=str(args.selection_aggregate),
                min_group_rows=int(args.selection_min_group_rows),
                group_prefixes=str(args.selection_group_prefixes),
                baseline_label=str(args.selection_baseline_label),
            )
        selection_details = combine_selection_metric_details(selection_details_by_bank)
        metric = float(selection_details['metric'])
        selection_eval_payload = None
        if selection_eval_banks:
            selection_eval_payload = {
                'bank_group_counts': selection_details['bank_group_counts'],
                'bank_metrics': selection_details['bank_metrics'],
                'bank_worst_groups': selection_details['bank_worst_groups'],
                'metric': float(metric),
            }
        event: dict[str, Any] = {
            'atom_consistency': atom_consistency_config_summary(args),
            'atom_dropout': atom_dropout_config_summary(args),
            'elapsed_seconds': time.perf_counter() - started,
            'event': 'eval',
            'run_name': str(args.run_name),
            'scalar_ablation': str(args.scalar_ablation),
            'scalar_dropout': scalar_dropout_config_summary(args),
            'selection_aggregate': str(args.selection_aggregate),
            'selection_baseline_label': selection_details['baseline_label'],
            'selection_group_count': int(selection_details['group_count']),
            'selection_group_prefixes': str(args.selection_group_prefixes),
            'selection_group_values': selection_details['group_values'],
            'selection_label': str(args.selection_label),
            'selection_metric_name': str(args.selection_metric),
            'selection_worst_group': selection_details['worst_group'],
            'step': int(step),
            'selection_metric': float(metric),
            'sampling': sampling_summary,
            'eval': eval_groups,
            'trainable_parameters': {
                'head': int(sum(p.numel() for p in head.parameters() if p.requires_grad)),
                'retriever': int(sum(p.numel() for p in retriever.parameters() if p.requires_grad)),
            },
        }
        if selection_eval_payload is not None:
            event['selection_eval'] = selection_eval_payload
        if loss_payload:
            event.update(loss_payload)
        emit_event(event)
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
            step_path = args.output_dir / f'rankstage_l2_atom_transformer_step{step}.pt'
            save_checkpoint(
                step_path,
                args=args,
                head=head,
                event=event,
                train=train,
                eval_bank=eval_bank,
            )
            saved_step_checkpoints[str(step)] = str(step_path)
        return event

    initial_event = emit_eval(0)
    if bool(args.rollback_on_selection_regression):
        accepted_metric = float(initial_event['selection_metric'])
        accepted_head_state = clone_head_state()
        accepted_optimizer_state = clone_optimizer_state()
    last_losses: dict[str, float] = {}
    for step in range(1, int(args.steps) + 1):
        head.train()
        rows = sample_positions(train_rows, int(args.batch_size), sampling_plan)
        payload = score_batch(
            head=head,
            retriever=retriever,
            bank=train,
            rows=rows,
            device=device,
            scalar_ablation=str(args.scalar_ablation),
            args=args,
            atom_dropout=True,
        )
        losses = compute_losses(
            payload=payload,
            bank=train,
            rows=rows,
            args=args,
            device=device,
        )
        loss = weighted_total_loss(losses, args)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        last_losses = {
            f'loss_{key}': float(value.detach().item())
            for key, value in losses.items()
        }
        last_losses['loss_total'] = float(loss.detach().item())
        should_eval = (
            int(args.eval_every) > 0
            and step % int(args.eval_every) == 0
        ) or step == int(args.steps)
        if should_eval:
            event = emit_eval(step, last_losses)
            if bool(args.rollback_on_selection_regression):
                metric = float(event['selection_metric'])
                required_metric = accepted_metric + float(args.rollback_min_delta)
                if metric + 1.0e-12 < required_metric:
                    if accepted_head_state is None or accepted_optimizer_state is None:
                        raise RuntimeError('rollback state is not initialized')
                    head.load_state_dict(accepted_head_state)
                    optimizer.load_state_dict(accepted_optimizer_state)
                    rollback_count += 1
                    emit_event(
                        {
                            'accepted_metric': float(accepted_metric),
                            'accepted_step': int(accepted_step),
                            'elapsed_seconds': time.perf_counter() - started,
                            'event': 'rollback',
                            'rejected_metric': float(metric),
                            'rollback_count': int(rollback_count),
                            'rollback_min_delta': float(args.rollback_min_delta),
                            'run_name': str(args.run_name),
                            'step': int(step),
                        },
                    )
                else:
                    accepted_metric = float(metric)
                    accepted_step = int(step)
                    accepted_head_state = clone_head_state()
                    accepted_optimizer_state = clone_optimizer_state()

    if best_path.exists():
        payload = torch.load(best_path, map_location='cpu', weights_only=False)
        head.load_state_dict(payload['head_state'])
        head.to(device)

    test_results = {
        bank.name: evaluate_all_groups(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=str(args.scalar_ablation),
        )
        for bank in test_banks
    }
    summary = {
        'best_event': best_event,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'config': json_safe(vars(args)),
        'elapsed_seconds': time.perf_counter() - started,
        'eval_summary': summarize_bank(eval_bank),
        'last_losses': last_losses,
        'run_name': str(args.run_name),
        'rollback': {
            'accepted_metric': float(accepted_metric),
            'accepted_step': int(accepted_step),
            'count': int(rollback_count),
            'enabled': bool(args.rollback_on_selection_regression),
            'min_delta': float(args.rollback_min_delta),
        },
        'sampling': sampling_summary,
        'saved_step_checkpoints': saved_step_checkpoints,
        'scalar_feature_names': list(SCALAR_FEATURE_NAMES),
        'selection_eval_summary': {
            bank.name: summarize_bank(bank)
            for bank in selection_eval_banks
        },
        'test': test_results,
        'test_summary': {
            bank.name: summarize_bank(bank)
            for bank in test_banks
        },
        'train_summary': summarize_bank(train),
        'trainable_parameters': {
            'head': int(sum(p.numel() for p in head.parameters() if p.requires_grad)),
            'retriever': int(sum(p.numel() for p in retriever.parameters() if p.requires_grad)),
        },
    }
    write_json(args.output_dir / 'rankstage_l2_atom_transformer_summary.json', summary)
    print(
        json.dumps(
            {
                'event': 'summary',
                'best_metric': best_metric,
                'best_step': None if best_event is None else best_event.get('step'),
                'best_path': str(best_path),
                'output_dir': str(args.output_dir),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
