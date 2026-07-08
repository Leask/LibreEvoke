#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from analyze_rankstage_l2_rootcause_ood import (
    finite_float,
    infer_label_source,
    mean,
    positive_position_bucket,
    positive_rank_in_order,
    rate,
    split_surface,
    stable_desc_order,
    write_jsonl,
)
from eval_rankstage_l2_atom_transformer_reranker import (
    load_head,
    resolve_scalar_ablation,
)
from eval_rankstage_l2_frozen_atom_head import (
    OodEvalBank,
    load_ood_eval_bank,
    metric_rows_for_scores,
    root_label,
    summarize_bank,
)
from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_atom_transformer_reranker import AtomSlateTransformer, freeze_module


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-rootcause-ood-v2'
BASELINE_LABEL = 'baseline_head'
ATOM_BASELINE_LABEL = 'm6e_atom'
TEACHER_LABEL = 'teacher_dense'
MASK_LABEL_PREFIX = 'mask_'
CHANNELS = (
    'query',
    'doc_original_top1',
    'doc_first_positive',
    'doc_slate_max',
    'overlap_original_top1',
    'overlap_first_positive',
    'overlap_slate_max',
    'product_original_top1',
    'product_first_positive',
    'product_slate_max',
)
TARGET_KEYS = (
    'bank',
    'surface',
    'source_family',
    'row_category',
    'label_source',
    'positive_position_bucket',
    'failure',
    'large_loss',
    'rank1_demotion',
    'teacher_helped_student_hurt',
)


def log(message: str) -> None:
    print(f'[rankstage_l2_atom_shortcuts] {message}', flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build atom-id activation dumps, source/failure enrichment tables, '
            'and optional atom-mask stress tests for RankStage-L2.'
        ),
    )
    parser.add_argument('--head-checkpoint', type=Path, required=True)
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=256)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--top-atoms-per-channel', type=int, default=16)
    parser.add_argument('--top-enrichment-rows', type=int, default=5000)
    parser.add_argument('--min-atom-count', type=int, default=20)
    parser.add_argument('--min-group-count', type=int, default=20)
    parser.add_argument('--min-joint-count', type=int, default=5)
    parser.add_argument('--mask-top-atoms', type=int, default=64)
    parser.add_argument(
        '--disable-mask-stress',
        action='store_true',
        help='Only write atom activation/enrichment tables; skip atom masking.',
    )
    parser.add_argument(
        '--scalar-ablation',
        default='auto',
        help='Scalar ablation for head scoring. Use auto to honor checkpoint config.',
    )
    parser.add_argument('--delta-scale-override', type=float, default=None)
    parser.add_argument('--large-loss-threshold', type=float, default=-0.05)
    parser.add_argument('--seed', type=int, default=42920)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def safe_group_value(value: Any) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    text = str(value or 'unknown')
    return text if text else 'unknown'


def first_positive_index(labels: Sequence[float], candidate_k: int) -> int | None:
    for index, value in enumerate(labels[:candidate_k]):
        if finite_float(value) > 0.0:
            return index
    return None


def topk_positive_atoms(values: torch.Tensor, k: int) -> tuple[list[int], list[float]]:
    if k <= 0 or values.numel() == 0:
        return [], []
    use_k = min(int(k), int(values.numel()))
    top_values, top_indices = torch.topk(values.detach().float(), k=use_k, dim=-1)
    atom_ids: list[int] = []
    atom_values: list[float] = []
    for atom_id, value in zip(top_indices.cpu().tolist(), top_values.cpu().tolist()):
        value = finite_float(value)
        if value <= 0.0:
            continue
        atom_ids.append(int(atom_id))
        atom_values.append(value)
    return atom_ids, atom_values


def add_channel_atoms(
    row: dict[str, Any],
    channel: str,
    values: torch.Tensor | None,
    *,
    top_k: int,
) -> None:
    if values is None:
        atom_ids: list[int] = []
        atom_values: list[float] = []
    else:
        atom_ids, atom_values = topk_positive_atoms(values, top_k)
    row[f'{channel}_atom_ids'] = atom_ids
    row[f'{channel}_atom_values'] = atom_values


def activation_events(row: dict[str, Any]) -> set[tuple[str, int]]:
    events: set[tuple[str, int]] = set()
    any_atoms: set[int] = set()
    for channel in CHANNELS:
        for atom_id in row.get(f'{channel}_atom_ids') or []:
            atom_id = int(atom_id)
            events.add((channel, atom_id))
            any_atoms.add(atom_id)
    for atom_id in any_atoms:
        events.add(('any', atom_id))
    return events


def binary_mi_bits(n11: int, n10: int, n01: int, n00: int) -> float:
    total = n11 + n10 + n01 + n00
    if total <= 0:
        return 0.0
    p11 = n11 / total
    p10 = n10 / total
    p01 = n01 / total
    p00 = n00 / total
    px1 = (n11 + n10) / total
    px0 = (n01 + n00) / total
    py1 = (n11 + n01) / total
    py0 = (n10 + n00) / total
    output = 0.0
    for pxy, px, py in (
        (p11, px1, py1),
        (p10, px1, py0),
        (p01, px0, py1),
        (p00, px0, py0),
    ):
        if pxy > 0.0 and px > 0.0 and py > 0.0:
            output += pxy * math.log2(pxy / (px * py))
    return float(output)


def summarize_enrichment(
    rows: Sequence[dict[str, Any]],
    *,
    min_atom_count: int,
    min_group_count: int,
    min_joint_count: int,
    top_rows: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    total_rows = len(rows)
    target_counts: Counter[tuple[str, str]] = Counter()
    active_counts: Counter[tuple[str, int]] = Counter()
    joint_counts: Counter[tuple[str, int, str, str]] = Counter()

    for row in rows:
        targets = {
            key: safe_group_value(row.get(key))
            for key in TARGET_KEYS
        }
        for key, value in targets.items():
            target_counts[(key, value)] += 1
        for channel, atom_id in activation_events(row):
            active_counts[(channel, atom_id)] += 1
            for key, value in targets.items():
                joint_counts[(channel, atom_id, key, value)] += 1

    enrichment_rows: list[dict[str, Any]] = []
    for (channel, atom_id, target_key, target_value), joint_count in joint_counts.items():
        atom_count = active_counts[(channel, atom_id)]
        group_count = target_counts[(target_key, target_value)]
        if atom_count < int(min_atom_count):
            continue
        if group_count < int(min_group_count):
            continue
        if joint_count < int(min_joint_count):
            continue
        n11 = int(joint_count)
        n10 = int(atom_count - joint_count)
        n01 = int(group_count - joint_count)
        n00 = int(total_rows - n11 - n10 - n01)
        p_group = group_count / total_rows if total_rows else 0.0
        p_group_given_atom = joint_count / atom_count if atom_count else 0.0
        p_atom_given_group = joint_count / group_count if group_count else 0.0
        lift = p_group_given_atom / p_group if p_group > 0.0 else 0.0
        enrichment_rows.append(
            {
                'channel': channel,
                'atom_id': int(atom_id),
                'target_key': target_key,
                'target_value': target_value,
                'rows': total_rows,
                'atom_count': int(atom_count),
                'group_count': int(group_count),
                'joint_count': int(joint_count),
                'atom_rate': atom_count / total_rows if total_rows else 0.0,
                'group_rate': p_group,
                'p_group_given_atom': p_group_given_atom,
                'p_atom_given_group': p_atom_given_group,
                'lift': lift,
                'mi_bits': binary_mi_bits(n11, n10, n01, n00),
            },
        )
    enrichment_rows.sort(
        key=lambda row: (
            -float(row['mi_bits']),
            -float(row['lift']),
            -int(row['joint_count']),
            str(row['target_key']),
            str(row['channel']),
            int(row['atom_id']),
        ),
    )
    summary = {
        'total_rows': total_rows,
        'target_counts': {
            f'{key}:{value}': count
            for (key, value), count in sorted(target_counts.items())
        },
        'active_atom_pairs': len(active_counts),
        'joint_pairs': len(joint_counts),
        'returned_enrichment_rows': min(len(enrichment_rows), int(top_rows)),
        'candidate_enrichment_rows': len(enrichment_rows),
    }
    return enrichment_rows, summary


def select_atoms(
    enrichment_rows: Sequence[dict[str, Any]],
    *,
    target_key: str,
    target_value: str | None = None,
    limit: int,
) -> list[int]:
    selected: list[int] = []
    seen: set[int] = set()
    for row in enrichment_rows:
        if str(row.get('channel')) == 'any':
            continue
        if str(row.get('target_key')) != target_key:
            continue
        if target_value is not None and str(row.get('target_value')) != target_value:
            continue
        atom_id = int(row['atom_id'])
        if atom_id in seen:
            continue
        seen.add(atom_id)
        selected.append(atom_id)
        if len(selected) >= int(limit):
            break
    return selected


def mask_sets_from_enrichment(
    enrichment_rows: Sequence[dict[str, Any]],
    *,
    limit: int,
) -> dict[str, list[int]]:
    source = select_atoms(
        enrichment_rows,
        target_key='source_family',
        limit=limit,
    )
    failure = select_atoms(
        enrichment_rows,
        target_key='failure',
        target_value='true',
        limit=limit,
    )
    large_loss = select_atoms(
        enrichment_rows,
        target_key='large_loss',
        target_value='true',
        limit=limit,
    )
    demotion = select_atoms(
        enrichment_rows,
        target_key='rank1_demotion',
        target_value='true',
        limit=limit,
    )
    union: list[int] = []
    seen: set[int] = set()
    for atom_id in [*source, *failure, *large_loss, *demotion]:
        if atom_id not in seen:
            seen.add(atom_id)
            union.append(atom_id)
        if len(union) >= int(limit):
            break
    return {
        'source_mi': source,
        'failure_mi': failure,
        'large_loss_mi': large_loss,
        'rank1_demotion_mi': demotion,
        'union_mi': union,
    }


def score_bank_and_dump_atoms(
    *,
    head: AtomSlateTransformer,
    retriever: torch.nn.Module,
    bank: OodEvalBank,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str | None,
    candidate_k: int,
    top_atoms_per_channel: int,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    rows = torch.arange(bank.kept_rows, dtype=torch.long)
    score_chunks: dict[str, list[torch.Tensor]] = {
        BASELINE_LABEL: [],
        'base_score': [],
        ATOM_BASELINE_LABEL: [],
        TEACHER_LABEL: [],
    }
    activation_rows: list[dict[str, Any]] = []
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
            query_z = out.query.z.detach().float()
            doc_z = out.docs.z.detach().float()
            atom_scores = out.scores.detach().float()
            bm25_scores = bank.bm25_scores[batch_rows].to(device)
            payload = head(
                query_z=query_z,
                doc_z=doc_z,
                atom_scores=atom_scores,
                bm25_scores=bm25_scores,
                scalar_ablation=scalar_ablation,
            )
            score_chunks[BASELINE_LABEL].append(payload['final_scores'].detach().cpu())
            score_chunks['base_score'].append(payload['base_scores'].detach().cpu())
            score_chunks[ATOM_BASELINE_LABEL].append(atom_scores.detach().cpu())
            score_chunks[TEACHER_LABEL].append(bank.dense_scores[batch_rows].detach().cpu())

            for local_index, row_tensor in enumerate(batch_rows):
                row_index = int(row_tensor)
                labels = [finite_float(value) for value in bank.labels[row_index][:candidate_k]]
                positive_index = first_positive_index(labels, candidate_k)
                query_vec = query_z[local_index]
                doc_slate = doc_z[local_index, :candidate_k]
                query_positive_mask = (query_vec > 0.0).to(dtype=doc_slate.dtype)
                overlap_slate = doc_slate * query_positive_mask.unsqueeze(0)
                product_slate = doc_slate * query_vec.unsqueeze(0)
                row: dict[str, Any] = {
                    'bank': bank.name,
                    'candidate_root': str(bank.root),
                    'query_id': bank.query_ids[row_index],
                    'row_id': bank.row_ids[row_index],
                    'source_family': bank.source_families[row_index],
                    'row_category': bank.row_categories[row_index],
                    'split': bank.splits[row_index],
                    'candidate_k': int(candidate_k),
                }
                add_channel_atoms(row, 'query', query_vec, top_k=top_atoms_per_channel)
                add_channel_atoms(row, 'doc_original_top1', doc_slate[0], top_k=top_atoms_per_channel)
                add_channel_atoms(row, 'doc_slate_max', doc_slate.max(dim=0).values, top_k=top_atoms_per_channel)
                add_channel_atoms(row, 'overlap_original_top1', overlap_slate[0], top_k=top_atoms_per_channel)
                add_channel_atoms(row, 'overlap_slate_max', overlap_slate.max(dim=0).values, top_k=top_atoms_per_channel)
                add_channel_atoms(row, 'product_original_top1', product_slate[0], top_k=top_atoms_per_channel)
                add_channel_atoms(row, 'product_slate_max', product_slate.max(dim=0).values, top_k=top_atoms_per_channel)
                if positive_index is None:
                    add_channel_atoms(row, 'doc_first_positive', None, top_k=top_atoms_per_channel)
                    add_channel_atoms(row, 'overlap_first_positive', None, top_k=top_atoms_per_channel)
                    add_channel_atoms(row, 'product_first_positive', None, top_k=top_atoms_per_channel)
                else:
                    add_channel_atoms(row, 'doc_first_positive', doc_slate[positive_index], top_k=top_atoms_per_channel)
                    add_channel_atoms(row, 'overlap_first_positive', overlap_slate[positive_index], top_k=top_atoms_per_channel)
                    add_channel_atoms(row, 'product_first_positive', product_slate[positive_index], top_k=top_atoms_per_channel)
                activation_rows.append(row)
    scores = {
        label: torch.cat(chunks, dim=0)
        for label, chunks in score_chunks.items()
    }
    return scores, activation_rows


def enrich_activation_rows_with_metrics(
    *,
    bank: OodEvalBank,
    activation_rows: list[dict[str, Any]],
    scores: dict[str, torch.Tensor],
    candidate_k: int,
    large_loss_threshold: float,
) -> None:
    rows_by_label = {
        ATOM_BASELINE_LABEL: metric_rows_for_scores(
            bank=bank,
            label=ATOM_BASELINE_LABEL,
            scores=scores[ATOM_BASELINE_LABEL],
            depth=candidate_k,
        ),
        BASELINE_LABEL: metric_rows_for_scores(
            bank=bank,
            label=BASELINE_LABEL,
            scores=scores[BASELINE_LABEL],
            depth=candidate_k,
        ),
        TEACHER_LABEL: metric_rows_for_scores(
            bank=bank,
            label=TEACHER_LABEL,
            scores=scores[TEACHER_LABEL],
            depth=candidate_k,
        ),
        'original': metric_rows_for_scores(
            bank=bank,
            label='original',
            scores=None,
            depth=candidate_k,
        ),
    }
    for row_index, row in enumerate(activation_rows):
        labels = [finite_float(value) for value in bank.labels[row_index][:candidate_k]]
        original_first = positive_rank_in_order(labels, list(range(len(labels))))
        base_first = rows_by_label[ATOM_BASELINE_LABEL][row_index].get('first_positive_rank')
        baseline_first = rows_by_label[BASELINE_LABEL][row_index].get('first_positive_rank')
        teacher_first = rows_by_label[TEACHER_LABEL][row_index].get('first_positive_rank')
        baseline_delta = finite_float(rows_by_label[BASELINE_LABEL][row_index].get('ndcg@20')) - finite_float(
            rows_by_label[ATOM_BASELINE_LABEL][row_index].get('ndcg@20'),
        )
        teacher_delta = finite_float(rows_by_label[TEACHER_LABEL][row_index].get('ndcg@20')) - finite_float(
            rows_by_label[ATOM_BASELINE_LABEL][row_index].get('ndcg@20'),
        )
        rank1_demotion = bool(
            base_first == 1
            and (baseline_first is None or int(baseline_first) > 1)
        )
        row.update(
            {
                'surface': split_surface(bank=bank, row_index=row_index),
                'label_source': infer_label_source(
                    row_category=bank.row_categories[row_index],
                    root=bank.root,
                    split=bank.splits[row_index],
                ),
                'positive_position_bucket': positive_position_bucket(original_first),
                'positive_count_topk': sum(1 for value in labels if value > 0.0),
                'base_first_positive_rank': base_first,
                'baseline_first_positive_rank': baseline_first,
                'teacher_first_positive_rank': teacher_first,
                'baseline_delta_ndcg20_vs_m6e_atom': baseline_delta,
                'teacher_delta_ndcg20_vs_m6e_atom': teacher_delta,
                'failure': bool(baseline_delta < 0.0),
                'large_loss': bool(baseline_delta <= float(large_loss_threshold)),
                'rank1_demotion': rank1_demotion,
                'teacher_helped_student_hurt': bool(teacher_delta > 0.0 and baseline_delta < 0.0),
            },
        )


def zero_atom_ids(tensor: torch.Tensor, atom_ids: Sequence[int], *, dim: int) -> torch.Tensor:
    if not atom_ids:
        return tensor
    valid = sorted({int(atom_id) for atom_id in atom_ids if 0 <= int(atom_id) < tensor.shape[dim]})
    if not valid:
        return tensor
    output = tensor.clone()
    indices = torch.tensor(valid, dtype=torch.long, device=tensor.device)
    output.index_fill_(dim, indices, 0.0)
    return output


def score_bank_masks(
    *,
    head: AtomSlateTransformer,
    retriever: torch.nn.Module,
    bank: OodEvalBank,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str | None,
    candidate_k: int,
    mask_sets: dict[str, list[int]],
) -> dict[str, torch.Tensor]:
    labels = [BASELINE_LABEL, *[f'{MASK_LABEL_PREFIX}{name}' for name in mask_sets]]
    chunks: dict[str, list[torch.Tensor]] = {label: [] for label in labels}
    atom_chunks: list[torch.Tensor] = []
    teacher_chunks: list[torch.Tensor] = []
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
            query_z = out.query.z.detach().float()
            doc_z = out.docs.z.detach().float()
            atom_scores = out.scores.detach().float()
            bm25_scores = bank.bm25_scores[batch_rows].to(device)
            atom_chunks.append(atom_scores.detach().cpu())
            teacher_chunks.append(bank.dense_scores[batch_rows].detach().cpu())

            baseline_payload = head(
                query_z=query_z,
                doc_z=doc_z,
                atom_scores=atom_scores,
                bm25_scores=bm25_scores,
                scalar_ablation=scalar_ablation,
            )
            chunks[BASELINE_LABEL].append(baseline_payload['final_scores'].detach().cpu())

            for name, atom_ids in mask_sets.items():
                query_masked = zero_atom_ids(query_z, atom_ids, dim=1)
                doc_masked = zero_atom_ids(doc_z, atom_ids, dim=2)
                payload = head(
                    query_z=query_masked,
                    doc_z=doc_masked,
                    atom_scores=atom_scores,
                    bm25_scores=bm25_scores,
                    scalar_ablation=scalar_ablation,
                )
                chunks[f'{MASK_LABEL_PREFIX}{name}'].append(payload['final_scores'].detach().cpu())
    output = {
        label: torch.cat(parts, dim=0)
        for label, parts in chunks.items()
    }
    output[ATOM_BASELINE_LABEL] = torch.cat(atom_chunks, dim=0)
    output[TEACHER_LABEL] = torch.cat(teacher_chunks, dim=0)
    return output


def metric_delta(
    rows_by_label: dict[str, list[dict[str, Any]]],
    label: str,
    baseline_label: str,
    row_index: int,
    metric: str,
) -> float:
    return finite_float(rows_by_label[label][row_index].get(metric)) - finite_float(
        rows_by_label[baseline_label][row_index].get(metric),
    )


def build_mask_rows_for_bank(
    *,
    bank: OodEvalBank,
    scores_by_label: dict[str, torch.Tensor],
    mask_sets: dict[str, list[int]],
    candidate_k: int,
    large_loss_threshold: float,
) -> list[dict[str, Any]]:
    labels = [ATOM_BASELINE_LABEL, BASELINE_LABEL, TEACHER_LABEL, *[f'{MASK_LABEL_PREFIX}{name}' for name in mask_sets]]
    rows_by_label = {
        label: metric_rows_for_scores(
            bank=bank,
            label=label,
            scores=scores_by_label[label],
            depth=candidate_k,
        )
        for label in labels
    }
    output: list[dict[str, Any]] = []
    for row_index in range(bank.kept_rows):
        row_labels = [finite_float(value) for value in bank.labels[row_index][:candidate_k]]
        original_first = positive_rank_in_order(row_labels, list(range(len(row_labels))))
        base_first = rows_by_label[ATOM_BASELINE_LABEL][row_index].get('first_positive_rank')
        baseline_first = rows_by_label[BASELINE_LABEL][row_index].get('first_positive_rank')
        baseline_delta_vs_m6e = metric_delta(
            rows_by_label,
            BASELINE_LABEL,
            ATOM_BASELINE_LABEL,
            row_index,
            'ndcg@20',
        )
        baseline_rank1_demotion = bool(
            base_first == 1
            and (baseline_first is None or int(baseline_first) > 1)
        )
        baseline_large_loss = bool(baseline_delta_vs_m6e <= float(large_loss_threshold))
        baseline_scores = scores_by_label[BASELINE_LABEL][row_index].tolist()
        baseline_top = stable_desc_order(baseline_scores)[0] if baseline_scores else None
        for name, atom_ids in mask_sets.items():
            label = f'{MASK_LABEL_PREFIX}{name}'
            masked_first = rows_by_label[label][row_index].get('first_positive_rank')
            masked_delta_vs_m6e = metric_delta(
                rows_by_label,
                label,
                ATOM_BASELINE_LABEL,
                row_index,
                'ndcg@20',
            )
            mask_delta_vs_baseline = metric_delta(
                rows_by_label,
                label,
                BASELINE_LABEL,
                row_index,
                'ndcg@20',
            )
            masked_rank1_demotion = bool(
                base_first == 1
                and (masked_first is None or int(masked_first) > 1)
            )
            masked_large_loss = bool(masked_delta_vs_m6e <= float(large_loss_threshold))
            masked_scores = scores_by_label[label][row_index].tolist()
            masked_top = stable_desc_order(masked_scores)[0] if masked_scores else None
            output.append(
                {
                    'bank': bank.name,
                    'candidate_root': str(bank.root),
                    'query_id': bank.query_ids[row_index],
                    'row_id': bank.row_ids[row_index],
                    'source_family': bank.source_families[row_index],
                    'row_category': bank.row_categories[row_index],
                    'split': bank.splits[row_index],
                    'surface': split_surface(bank=bank, row_index=row_index),
                    'label_source': infer_label_source(
                        row_category=bank.row_categories[row_index],
                        root=bank.root,
                        split=bank.splits[row_index],
                    ),
                    'positive_position_bucket': positive_position_bucket(original_first),
                    'mask_set': name,
                    'masked_atom_count': len(atom_ids),
                    'candidate_k': candidate_k,
                    'positive_count_topk': sum(1 for value in row_labels if value > 0.0),
                    'base_first_positive_rank': base_first,
                    'baseline_first_positive_rank': baseline_first,
                    'masked_first_positive_rank': masked_first,
                    'baseline_delta_ndcg20_vs_m6e_atom': baseline_delta_vs_m6e,
                    'masked_delta_ndcg20_vs_m6e_atom': masked_delta_vs_m6e,
                    'mask_delta_ndcg20_vs_baseline': mask_delta_vs_baseline,
                    'baseline_rank1_demotion': baseline_rank1_demotion,
                    'masked_rank1_demotion': masked_rank1_demotion,
                    'rank1_demotion_change': int(masked_rank1_demotion) - int(baseline_rank1_demotion),
                    'baseline_large_loss': baseline_large_loss,
                    'masked_large_loss': masked_large_loss,
                    'large_loss_change': int(masked_large_loss) - int(baseline_large_loss),
                    'top1_changed': baseline_top != masked_top,
                    'baseline_top1_is_positive': False if baseline_top is None else bool(row_labels[baseline_top] > 0.0),
                    'masked_top1_is_positive': False if masked_top is None else bool(row_labels[masked_top] > 0.0),
                    'mean_abs_score_delta': mean(
                        [
                            abs(finite_float(after) - finite_float(before))
                            for before, after in zip(baseline_scores, masked_scores)
                        ],
                    ),
                    'max_abs_score_delta': max(
                        (
                            abs(finite_float(after) - finite_float(before))
                            for before, after in zip(baseline_scores, masked_scores)
                        ),
                        default=0.0,
                    ),
                },
            )
    return output


def aggregate_rows(
    rows: Sequence[dict[str, Any]],
    *,
    group_keys: Sequence[str],
    min_rows: int = 1,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not group_keys:
            key = 'all'
        else:
            key = ' | '.join(f'{name}:{row.get(name) or "unknown"}' for name in group_keys)
        groups.setdefault(key, []).append(row)
    output: list[dict[str, Any]] = []
    for group, group_rows in groups.items():
        if len(group_rows) < int(min_rows):
            continue
        output.append(
            {
                'group': group,
                'rows': len(group_rows),
                'mean_mask_delta_ndcg20_vs_baseline': mean(
                    [float(row['mask_delta_ndcg20_vs_baseline']) for row in group_rows],
                ),
                'median_mask_delta_ndcg20_vs_baseline': statistics.median(
                    [float(row['mask_delta_ndcg20_vs_baseline']) for row in group_rows],
                ),
                'negative_mask_rows': sum(
                    1 for row in group_rows if float(row['mask_delta_ndcg20_vs_baseline']) < 0.0
                ),
                'helpful_mask_rows': sum(
                    1 for row in group_rows if float(row['mask_delta_ndcg20_vs_baseline']) > 0.0
                ),
                'baseline_mean_delta_vs_m6e_atom': mean(
                    [float(row['baseline_delta_ndcg20_vs_m6e_atom']) for row in group_rows],
                ),
                'masked_mean_delta_vs_m6e_atom': mean(
                    [float(row['masked_delta_ndcg20_vs_m6e_atom']) for row in group_rows],
                ),
                'baseline_rank1_demotion_rate': rate(
                    [bool(row['baseline_rank1_demotion']) for row in group_rows],
                ),
                'masked_rank1_demotion_rate': rate(
                    [bool(row['masked_rank1_demotion']) for row in group_rows],
                ),
                'rank1_demotion_rate_change': mean(
                    [float(row['rank1_demotion_change']) for row in group_rows],
                ),
                'baseline_large_loss_rate': rate(
                    [bool(row['baseline_large_loss']) for row in group_rows],
                ),
                'masked_large_loss_rate': rate(
                    [bool(row['masked_large_loss']) for row in group_rows],
                ),
                'large_loss_rate_change': mean(
                    [float(row['large_loss_change']) for row in group_rows],
                ),
                'top1_changed_rate': rate([bool(row['top1_changed']) for row in group_rows]),
                'mean_abs_score_delta': mean(
                    [float(row['mean_abs_score_delta']) for row in group_rows],
                ),
                'max_abs_score_delta': max(
                    (float(row['max_abs_score_delta']) for row in group_rows),
                    default=0.0,
                ),
            },
        )
    output.sort(key=lambda row: str(row['group']))
    return output


def summarize_activation_distribution(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {'all': list(rows)}
    for key in ('bank', 'surface', 'source_family', 'label_source', 'positive_position_bucket'):
        for row in rows:
            groups.setdefault(f'{key}:{row.get(key) or "unknown"}', []).append(row)
    output: list[dict[str, Any]] = []
    for group, group_rows in groups.items():
        output.append(
            {
                'group': group,
                'rows': len(group_rows),
                'failure_rate': rate([bool(row['failure']) for row in group_rows]),
                'large_loss_rate': rate([bool(row['large_loss']) for row in group_rows]),
                'rank1_demotion_rate': rate([bool(row['rank1_demotion']) for row in group_rows]),
                'mean_baseline_delta_ndcg20_vs_m6e_atom': mean(
                    [float(row['baseline_delta_ndcg20_vs_m6e_atom']) for row in group_rows],
                ),
            },
        )
    output.sort(key=lambda row: (0 if row['group'] == 'all' else 1, str(row['group'])))
    return output


def top_enrichment(
    enrichment_rows: Sequence[dict[str, Any]],
    *,
    target_key: str,
    target_value: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in enrichment_rows:
        if str(row.get('target_key')) != target_key:
            continue
        if target_value is not None and str(row.get('target_value')) != target_value:
            continue
        selected.append(dict(row))
        if len(selected) >= int(limit):
            break
    return selected


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {summary['run_name']}",
        '',
        '## Inputs',
        '',
        f"- head_checkpoint: `{summary['head_checkpoint']}`",
        f"- init_checkpoint: `{summary['init_checkpoint']}`",
        f"- scalar_ablation: `{summary['scalar_ablation']}`",
        f"- activation_rows: `{summary['activation_rows']}`",
        f"- activation_rows_path: `{summary['activation_rows_path']}`",
        f"- enrichment_rows_path: `{summary['enrichment_rows_path']}`",
        f"- mask_stress_rows_path: `{summary.get('mask_stress_rows_path')}`",
        '',
        '## Top Source-Family Enriched Atoms',
        '',
        '| channel | atom | target | joint | atom_count | lift | MI bits |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    for row in summary['top_source_family_enrichment'][:30]:
        lines.append(
            '| {channel} | {atom_id} | {target_value} | {joint_count} | '
            '{atom_count} | {lift:.3f} | {mi_bits:.6f} |'.format(**row),
        )
    lines.extend(
        [
            '',
            '## Top Failure Enriched Atoms',
            '',
            '| channel | atom | target | joint | atom_count | lift | MI bits |',
            '| --- | ---: | --- | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in summary['top_failure_enrichment'][:30]:
        lines.append(
            '| {channel} | {atom_id} | {target_value} | {joint_count} | '
            '{atom_count} | {lift:.3f} | {mi_bits:.6f} |'.format(**row),
        )
    if summary.get('mask_stress_overall'):
        lines.extend(
            [
                '',
                '## Atom Mask Stress',
                '',
                '| group | rows | mean mask ΔNDCG@20 | masked Δ vs M6E | demotion change | large-loss change | top1 changed | mean score Δ |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            ],
        )
        for row in summary['mask_stress_overall']:
            lines.append(
                '| {group} | {rows} | {mean_mask_delta_ndcg20_vs_baseline:.6f} | '
                '{masked_mean_delta_vs_m6e_atom:.6f} | '
                '{rank1_demotion_rate_change:.6f} | {large_loss_rate_change:.6f} | '
                '{top1_changed_rate:.6f} | {mean_abs_score_delta:.6f} |'.format(**row),
            )
    lines.extend(
        [
            '',
            '## Coverage Notes',
            '',
        ],
    )
    for note in summary['coverage_notes']:
        lines.append(f"- {note}")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    log(f'loading head checkpoint: {args.head_checkpoint}')
    head_label, head, init_checkpoint, payload = load_head(
        args.head_checkpoint,
        device,
        delta_scale_override=args.delta_scale_override,
    )
    if args.init_checkpoint is not None:
        init_checkpoint = args.init_checkpoint
    if not str(init_checkpoint):
        raise ValueError(f'no init checkpoint found for head {args.head_checkpoint}')
    scalar_ablation = resolve_scalar_ablation(str(args.scalar_ablation), payload)
    log(f'loading retriever checkpoint: {init_checkpoint}')
    retriever = load_retriever(init_checkpoint, device=device)
    freeze_module(retriever)

    all_activation_rows: list[dict[str, Any]] = []
    bank_summaries: dict[str, Any] = {}
    for root_index, root in enumerate(args.candidate_root):
        log(f'loading bank {root_index + 1}/{len(args.candidate_root)}: {root}')
        bank = load_ood_eval_bank(
            root,
            name=root_label(root),
            candidate_k=int(args.candidate_k),
            max_rows=int(args.max_rows),
            seed=int(args.seed) + root_index,
        )
        bank_summaries[bank.name] = summarize_bank(bank)
        log(f'scoring/dumping atoms for {bank.name}: rows={bank.kept_rows}')
        scores, activation_rows = score_bank_and_dump_atoms(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=scalar_ablation,
            candidate_k=int(args.candidate_k),
            top_atoms_per_channel=int(args.top_atoms_per_channel),
        )
        enrich_activation_rows_with_metrics(
            bank=bank,
            activation_rows=activation_rows,
            scores=scores,
            candidate_k=int(args.candidate_k),
            large_loss_threshold=float(args.large_loss_threshold),
        )
        all_activation_rows.extend(activation_rows)
        log(f'finished {bank.name}: cumulative_rows={len(all_activation_rows)}')

    activation_rows_path = args.output_dir / 'atom_activation_rows.jsonl'
    log(f'writing activation rows: {activation_rows_path}')
    write_jsonl(activation_rows_path, all_activation_rows)

    enrichment_rows, enrichment_summary = summarize_enrichment(
        all_activation_rows,
        min_atom_count=int(args.min_atom_count),
        min_group_count=int(args.min_group_count),
        min_joint_count=int(args.min_joint_count),
        top_rows=int(args.top_enrichment_rows),
    )
    enrichment_rows_to_write = enrichment_rows[: int(args.top_enrichment_rows)]
    enrichment_rows_path = args.output_dir / 'atom_enrichment_rows.jsonl'
    log(f'writing enrichment rows: {enrichment_rows_path}')
    write_jsonl(enrichment_rows_path, enrichment_rows_to_write)

    mask_sets = mask_sets_from_enrichment(
        enrichment_rows,
        limit=int(args.mask_top_atoms),
    )
    mask_stress_rows: list[dict[str, Any]] = []
    if not args.disable_mask_stress and any(mask_sets.values()):
        log(f'running mask stress with sets: { {key: len(value) for key, value in mask_sets.items()} }')
        for root_index, root in enumerate(args.candidate_root):
            bank = load_ood_eval_bank(
                root,
                name=root_label(root),
                candidate_k=int(args.candidate_k),
                max_rows=int(args.max_rows),
                seed=int(args.seed) + root_index,
            )
            scores_by_label = score_bank_masks(
                head=head,
                retriever=retriever,
                bank=bank,
                batch_size=int(args.eval_batch_size),
                device=device,
                scalar_ablation=scalar_ablation,
                candidate_k=int(args.candidate_k),
                mask_sets=mask_sets,
            )
            mask_stress_rows.extend(
                build_mask_rows_for_bank(
                    bank=bank,
                    scores_by_label=scores_by_label,
                    mask_sets=mask_sets,
                    candidate_k=int(args.candidate_k),
                    large_loss_threshold=float(args.large_loss_threshold),
                ),
            )
            log(f'finished mask stress {bank.name}: cumulative_mask_rows={len(mask_stress_rows)}')

    mask_stress_rows_path = args.output_dir / 'atom_mask_stress_rows.jsonl'
    if mask_stress_rows:
        log(f'writing mask stress rows: {mask_stress_rows_path}')
        write_jsonl(mask_stress_rows_path, mask_stress_rows)

    summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'device': str(device),
        'head_checkpoint': str(args.head_checkpoint),
        'head_label': head_label,
        'init_checkpoint': str(init_checkpoint),
        'candidate_roots': [str(path) for path in args.candidate_root],
        'candidate_k': int(args.candidate_k),
        'max_rows': int(args.max_rows),
        'top_atoms_per_channel': int(args.top_atoms_per_channel),
        'scalar_ablation': scalar_ablation,
        'scalar_ablation_request': str(args.scalar_ablation),
        'effective_delta_scale': float(head.delta_scale),
        'large_loss_threshold': float(args.large_loss_threshold),
        'bank_summaries': bank_summaries,
        'activation_rows': len(all_activation_rows),
        'activation_rows_path': str(activation_rows_path),
        'enrichment_rows_path': str(enrichment_rows_path),
        'enrichment_summary': enrichment_summary,
        'top_source_family_enrichment': top_enrichment(
            enrichment_rows,
            target_key='source_family',
            limit=50,
        ),
        'top_failure_enrichment': top_enrichment(
            enrichment_rows,
            target_key='failure',
            target_value='true',
            limit=50,
        ),
        'top_large_loss_enrichment': top_enrichment(
            enrichment_rows,
            target_key='large_loss',
            target_value='true',
            limit=50,
        ),
        'top_rank1_demotion_enrichment': top_enrichment(
            enrichment_rows,
            target_key='rank1_demotion',
            target_value='true',
            limit=50,
        ),
        'activation_distribution': summarize_activation_distribution(all_activation_rows),
        'mask_sets': mask_sets,
        'mask_stress_rows': len(mask_stress_rows),
        'mask_stress_rows_path': str(mask_stress_rows_path) if mask_stress_rows else None,
        'mask_stress_overall': aggregate_rows(
            mask_stress_rows,
            group_keys=('mask_set',),
        ) if mask_stress_rows else [],
        'mask_stress_by_surface': aggregate_rows(
            mask_stress_rows,
            group_keys=('mask_set', 'surface'),
        ) if mask_stress_rows else [],
        'mask_stress_by_positive_position': aggregate_rows(
            mask_stress_rows,
            group_keys=('mask_set', 'positive_position_bucket'),
        ) if mask_stress_rows else [],
        'mask_stress_by_source_family': aggregate_rows(
            mask_stress_rows,
            group_keys=('mask_set', 'source_family'),
            min_rows=25,
        ) if mask_stress_rows else [],
        'coverage_notes': [
            'Atom activation dump stores top positive atom ids/values per row and channel; it is not a raw full-vector dump.',
            'doc_slate_max/overlap_slate_max/product_slate_max use max activation across the scored top-k candidate slate.',
            'MI/enrichment is one-vs-rest for each target value and atom-active event, with no causal claim by itself.',
            'Mask stress zeros selected atom ids in query_z/doc_z before the transformer head only; original m6e atom_scores/base scalar remain unchanged.',
            'A useful shortcut atom should show both high enrichment and a meaningful mask-stress movement on OOD/failure groups.',
        ],
    }
    summary_path = args.output_dir / 'atom_shortcut_summary.json'
    log(f'writing summary: {summary_path}')
    write_json(summary_path, summary)
    write_markdown(args.output_dir / 'atom_shortcut_summary.md', summary)
    return summary


def main() -> None:
    args = parse_args()
    summary = evaluate(args)
    print(json.dumps({'run_name': summary['run_name'], 'activation_rows': summary['activation_rows']}, sort_keys=True))


if __name__ == '__main__':
    main()
