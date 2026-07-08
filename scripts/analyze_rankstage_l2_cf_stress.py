#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from analyze_rankstage_l2_rootcause_ood import (
    finite_float,
    mean,
    positive_position_bucket,
    positive_rank_in_order,
    split_surface,
    write_jsonl,
)
from eval_rankstage_l2_atom_transformer_reranker import (
    load_head,
    resolve_scalar_ablation,
)
from eval_rankstage_l2_frozen_atom_head import (
    METRIC_KEYS,
    OodEvalBank,
    load_ood_eval_bank,
    metric_rows_for_scores,
    root_label,
    summarize_bank,
)
from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_atom_transformer_reranker import (
    SCALAR_FEATURE_NAMES,
    AtomSlateTransformer,
    freeze_module,
    row_minmax,
    scalar_ablation_indices,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-rootcause-ood-v2'
BASELINE_LABEL = 'baseline_head'
ATOM_BASELINE_LABEL = 'm6e_atom'
TEACHER_LABEL = 'teacher_dense'
DEFAULT_PERTURBATIONS = (
    'bm25_permute_slate',
    'bm25_permute_source',
    'bm25_clip_margin',
    'rank_permute_slate',
)
RANK_SCALAR_NAMES = (
    'original_rank_norm',
    'original_recip_rank',
    'original_log_rank',
)


def log(message: str) -> None:
    print(f'[rankstage_l2_cf_stress] {message}', flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run label-invariant counterfactual feature stress tests for a '
            'RankStage-L2 atom transformer checkpoint.'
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
    parser.add_argument(
        '--scalar-ablation',
        default='none',
        help=(
            'Scalar ablation while scoring baseline and perturbations. Use '
            'none for full-scalar stress, bm25 for zero-BM25-scalar control.'
        ),
    )
    parser.add_argument(
        '--delta-scale-override',
        type=float,
        default=None,
        help='Override checkpoint delta_scale at scoring time.',
    )
    parser.add_argument(
        '--perturbation',
        action='append',
        choices=DEFAULT_PERTURBATIONS,
        default=[],
        help='Counterfactual perturbation to run. Defaults to all.',
    )
    parser.add_argument(
        '--bm25-clip-margin',
        type=float,
        default=0.0,
        help=(
            'If >0, clip each slate BM25 top1-top2 margin to this raw-score '
            'value. Otherwise use --bm25-clip-margin-quantile across loaded rows.'
        ),
    )
    parser.add_argument('--bm25-clip-margin-quantile', type=float, default=0.50)
    parser.add_argument('--large-loss-threshold', type=float, default=-0.05)
    parser.add_argument('--seed', type=int, default=42890)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def stable_desc_order(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-finite_float(scores[index]), index))


def first_positive_rank_value(value: Any, candidate_k: int) -> int:
    if value is None:
        return int(candidate_k) + 1
    return int(value)


def rate(values: Sequence[bool]) -> float:
    return sum(1 for value in values if value) / len(values) if values else 0.0


def quantile(values: Sequence[float], q: float) -> float:
    clean = sorted(finite_float(value) for value in values if math.isfinite(finite_float(value)))
    if not clean:
        return 0.0
    q = min(1.0, max(0.0, float(q)))
    position = q * (len(clean) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return clean[low]
    weight = position - low
    return clean[low] * (1.0 - weight) + clean[high] * weight


def top_margin_tensor(scores: torch.Tensor) -> torch.Tensor:
    if scores.shape[-1] < 2:
        return torch.zeros(scores.shape[:-1], dtype=scores.dtype)
    top2 = scores.float().topk(k=2, dim=-1).values
    return top2[..., 0] - top2[..., 1]


def rank_positions(scores: Sequence[float]) -> list[float]:
    ordered = stable_desc_order(scores)
    ranks = [0.0] * len(ordered)
    for rank, index in enumerate(ordered, start=1):
        ranks[index] = float(rank)
    return ranks


def pearson(values_a: Sequence[float], values_b: Sequence[float]) -> float:
    if len(values_a) != len(values_b) or len(values_a) < 2:
        return 0.0
    mean_a = statistics.fmean(values_a)
    mean_b = statistics.fmean(values_b)
    centered_a = [float(value) - mean_a for value in values_a]
    centered_b = [float(value) - mean_b for value in values_b]
    denom_a = math.sqrt(sum(value * value for value in centered_a))
    denom_b = math.sqrt(sum(value * value for value in centered_b))
    denom = denom_a * denom_b
    if denom <= 1.0e-12:
        return 0.0
    return sum(a * b for a, b in zip(centered_a, centered_b)) / denom


def spearman_from_scores(scores_a: Sequence[float], scores_b: Sequence[float]) -> float:
    return pearson(rank_positions(scores_a), rank_positions(scores_b))


def bm25_permute_within_slate(bm25: torch.Tensor, *, seed: int) -> torch.Tensor:
    output = bm25.clone()
    generator = torch.Generator(device='cpu')
    for row_index in range(output.shape[0]):
        generator.manual_seed(int(seed) + row_index * 9973)
        order = torch.randperm(output.shape[1], generator=generator)
        output[row_index] = output[row_index, order]
    return output


def bm25_permute_within_source(
    bm25: torch.Tensor,
    source_families: Sequence[str],
    *,
    seed: int,
) -> torch.Tensor:
    output = bm25.clone()
    groups: dict[str, list[int]] = {}
    for index, source in enumerate(source_families):
        groups.setdefault(str(source or 'unknown'), []).append(index)
    rng = random.Random(int(seed))
    for source, indices in sorted(groups.items()):
        if len(indices) < 2:
            continue
        shuffled = list(indices)
        rng.shuffle(shuffled)
        if shuffled == indices:
            shuffled = shuffled[1:] + shuffled[:1]
        output[indices] = bm25[shuffled]
    return output


def bm25_clip_top_margin(bm25: torch.Tensor, *, margin: float) -> torch.Tensor:
    output = bm25.clone()
    if output.shape[1] < 2:
        return output
    for row_index in range(output.shape[0]):
        values = output[row_index]
        order = torch.argsort(values, descending=True, stable=True)
        top = int(order[0])
        second = int(order[1])
        current_margin = float(values[top] - values[second])
        if current_margin > float(margin):
            output[row_index, top] = values[second] + float(margin)
    return output


def rank_permutation_indices(rows: int, candidate_k: int, *, seed: int) -> torch.Tensor:
    output = torch.empty((rows, candidate_k), dtype=torch.long)
    generator = torch.Generator(device='cpu')
    for row_index in range(rows):
        generator.manual_seed(int(seed) + row_index * 104729)
        output[row_index] = torch.randperm(candidate_k, generator=generator)
    return output


def apply_rank_scalar_permutation(
    scalar: torch.Tensor,
    permutation: torch.Tensor,
) -> torch.Tensor:
    output = scalar.clone()
    permutation = permutation.to(device=scalar.device)
    for name in RANK_SCALAR_NAMES:
        feature_index = SCALAR_FEATURE_NAMES.index(name)
        output[..., feature_index] = output[..., feature_index].gather(dim=1, index=permutation)
    return output


def head_forward_with_scalar(
    *,
    head: AtomSlateTransformer,
    query_z: torch.Tensor,
    doc_z: torch.Tensor,
    atom_scores: torch.Tensor,
    bm25_scores: torch.Tensor,
    scalar: torch.Tensor,
    scalar_ablation: str | None,
) -> dict[str, torch.Tensor]:
    doc_pool = head.pool_atoms(doc_z)
    overlap_z = doc_z * (query_z > 0.0).to(dtype=doc_z.dtype).unsqueeze(1)
    product_z = doc_z * query_z.unsqueeze(1)
    overlap_pool = head.pool_atoms(overlap_z)
    product_pool = head.pool_atoms(product_z)
    ablated = scalar_ablation_indices(scalar_ablation)
    if ablated:
        scalar = scalar.clone()
        scalar[..., ablated] = 0.0
    candidate_input = torch.cat([doc_pool, overlap_pool, product_pool, scalar], dim=-1)
    encoded = head.candidate_encoder(candidate_input)
    slate = head.transformer(encoded)
    raw_delta = head.score_head(slate).squeeze(-1)
    if head.delta_activation == 'tanh':
        delta = head.delta_scale * torch.tanh(raw_delta)
    else:
        delta = head.delta_scale * raw_delta
    base = row_minmax(atom_scores) + head.base_bm25_weight * row_minmax(bm25_scores)
    return {
        'base_scores': base,
        'delta': delta,
        'final_scores': base + delta,
        'raw_delta': raw_delta,
        'scalar_features': scalar,
    }


def score_bank_counterfactuals(
    *,
    head: AtomSlateTransformer,
    retriever: torch.nn.Module,
    bank: OodEvalBank,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str | None,
    perturbations: Sequence[str],
    bm25_by_label: dict[str, torch.Tensor],
    rank_perm: torch.Tensor,
) -> dict[str, torch.Tensor]:
    labels = [BASELINE_LABEL, *perturbations]
    chunks: dict[str, list[torch.Tensor]] = {label: [] for label in labels}
    atom_chunks: list[torch.Tensor] = []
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
            atom_chunks.append(atom_scores.detach().cpu())

            baseline_bm25 = bm25_by_label[BASELINE_LABEL][batch_rows].to(device)
            baseline_payload = head(
                query_z=query_z,
                doc_z=doc_z,
                atom_scores=atom_scores,
                bm25_scores=baseline_bm25,
                scalar_ablation=scalar_ablation,
            )
            chunks[BASELINE_LABEL].append(baseline_payload['final_scores'].detach().cpu())

            for label in perturbations:
                bm25_scores = bm25_by_label.get(label, bm25_by_label[BASELINE_LABEL])
                bm25_batch = bm25_scores[batch_rows].to(device)
                if label == 'rank_permute_slate':
                    scalar = head.scalar_features(
                        query_z=query_z,
                        doc_z=doc_z,
                        atom_scores=atom_scores,
                        bm25_scores=bm25_batch,
                    )
                    scalar = apply_rank_scalar_permutation(
                        scalar,
                        rank_perm[batch_rows],
                    )
                    payload = head_forward_with_scalar(
                        head=head,
                        query_z=query_z,
                        doc_z=doc_z,
                        atom_scores=atom_scores,
                        bm25_scores=bm25_batch,
                        scalar=scalar,
                        scalar_ablation=scalar_ablation,
                    )
                else:
                    payload = head(
                        query_z=query_z,
                        doc_z=doc_z,
                        atom_scores=atom_scores,
                        bm25_scores=bm25_batch,
                        scalar_ablation=scalar_ablation,
                    )
                chunks[label].append(payload['final_scores'].detach().cpu())
    output = {
        label: torch.cat(parts, dim=0)
        for label, parts in chunks.items()
    }
    output[ATOM_BASELINE_LABEL] = torch.cat(atom_chunks, dim=0)
    output[TEACHER_LABEL] = bank.dense_scores.clone()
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


def build_cf_rows_for_bank(
    *,
    bank: OodEvalBank,
    scores_by_label: dict[str, torch.Tensor],
    perturbations: Sequence[str],
    candidate_k: int,
    large_loss_threshold: float,
) -> list[dict[str, Any]]:
    rows_by_label = {
        label: metric_rows_for_scores(
            bank=bank,
            label=label,
            scores=scores_by_label[label],
            depth=candidate_k,
        )
        for label in (ATOM_BASELINE_LABEL, BASELINE_LABEL, TEACHER_LABEL, *perturbations)
    }
    output: list[dict[str, Any]] = []
    for row_index in range(bank.kept_rows):
        labels = [finite_float(value) for value in bank.labels[row_index][:candidate_k]]
        original_first = positive_rank_in_order(labels, list(range(len(labels))))
        positive_index = None if original_first is None else int(original_first) - 1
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
        teacher_scores = scores_by_label[TEACHER_LABEL][row_index].tolist()
        baseline_teacher_corr = spearman_from_scores(baseline_scores, teacher_scores)
        baseline_top = stable_desc_order(baseline_scores)[0] if baseline_scores else None
        for perturbation in perturbations:
            perturbed_first = rows_by_label[perturbation][row_index].get('first_positive_rank')
            perturbed_delta_vs_m6e = metric_delta(
                rows_by_label,
                perturbation,
                ATOM_BASELINE_LABEL,
                row_index,
                'ndcg@20',
            )
            cf_delta_ndcg20 = metric_delta(
                rows_by_label,
                perturbation,
                BASELINE_LABEL,
                row_index,
                'ndcg@20',
            )
            perturbed_rank1_demotion = bool(
                base_first == 1
                and (perturbed_first is None or int(perturbed_first) > 1)
            )
            perturbed_large_loss = bool(perturbed_delta_vs_m6e <= float(large_loss_threshold))
            perturbed_scores = scores_by_label[perturbation][row_index].tolist()
            perturbed_top = stable_desc_order(perturbed_scores)[0] if perturbed_scores else None
            teacher_corr = spearman_from_scores(perturbed_scores, teacher_scores)
            if positive_index is None:
                score_top_positive_delta = None
            else:
                score_top_positive_delta = (
                    finite_float(perturbed_scores[positive_index])
                    - finite_float(baseline_scores[positive_index])
                )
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
                    'perturbation': perturbation,
                    'candidate_k': candidate_k,
                    'positive_position_bucket': positive_position_bucket(original_first),
                    'positive_count_topk': sum(1 for value in labels if value > 0.0),
                    'base_first_positive_rank': base_first,
                    'baseline_first_positive_rank': baseline_first,
                    'perturbed_first_positive_rank': perturbed_first,
                    'delta_first_positive_rank': (
                        first_positive_rank_value(perturbed_first, candidate_k)
                        - first_positive_rank_value(baseline_first, candidate_k)
                    ),
                    'baseline_delta_ndcg20_vs_m6e_atom': baseline_delta_vs_m6e,
                    'perturbed_delta_ndcg20_vs_m6e_atom': perturbed_delta_vs_m6e,
                    'cf_delta_ndcg20_vs_baseline': cf_delta_ndcg20,
                    'baseline_rank1_demotion': baseline_rank1_demotion,
                    'perturbed_rank1_demotion': perturbed_rank1_demotion,
                    'rank1_demotion_change': int(perturbed_rank1_demotion) - int(baseline_rank1_demotion),
                    'baseline_large_loss': baseline_large_loss,
                    'perturbed_large_loss': perturbed_large_loss,
                    'large_loss_change': int(perturbed_large_loss) - int(baseline_large_loss),
                    'score_top_positive_delta': score_top_positive_delta,
                    'teacher_student_spearman_baseline': baseline_teacher_corr,
                    'teacher_student_spearman_perturbed': teacher_corr,
                    'teacher_student_spearman_change': teacher_corr - baseline_teacher_corr,
                    'max_abs_score_delta': max(
                        (
                            abs(finite_float(after) - finite_float(before))
                            for before, after in zip(baseline_scores, perturbed_scores)
                        ),
                        default=0.0,
                    ),
                    'mean_abs_score_delta': mean(
                        [
                            abs(finite_float(after) - finite_float(before))
                            for before, after in zip(baseline_scores, perturbed_scores)
                        ],
                    ),
                    'top1_changed': baseline_top != perturbed_top,
                    'baseline_top1_is_positive': (
                        False
                        if baseline_top is None
                        else bool(labels[baseline_top] > 0.0)
                    ),
                    'perturbed_top1_is_positive': (
                        False
                        if perturbed_top is None
                        else bool(labels[perturbed_top] > 0.0)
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
                'mean_cf_delta_ndcg20_vs_baseline': mean(
                    [float(row['cf_delta_ndcg20_vs_baseline']) for row in group_rows],
                ),
                'median_cf_delta_ndcg20_vs_baseline': statistics.median(
                    [float(row['cf_delta_ndcg20_vs_baseline']) for row in group_rows],
                ),
                'negative_cf_rows': sum(
                    1 for row in group_rows if float(row['cf_delta_ndcg20_vs_baseline']) < 0.0
                ),
                'helpful_cf_rows': sum(
                    1 for row in group_rows if float(row['cf_delta_ndcg20_vs_baseline']) > 0.0
                ),
                'baseline_mean_delta_vs_m6e_atom': mean(
                    [float(row['baseline_delta_ndcg20_vs_m6e_atom']) for row in group_rows],
                ),
                'perturbed_mean_delta_vs_m6e_atom': mean(
                    [float(row['perturbed_delta_ndcg20_vs_m6e_atom']) for row in group_rows],
                ),
                'baseline_rank1_demotion_rate': rate(
                    [bool(row['baseline_rank1_demotion']) for row in group_rows],
                ),
                'perturbed_rank1_demotion_rate': rate(
                    [bool(row['perturbed_rank1_demotion']) for row in group_rows],
                ),
                'rank1_demotion_rate_change': mean(
                    [float(row['rank1_demotion_change']) for row in group_rows],
                ),
                'baseline_large_loss_rate': rate(
                    [bool(row['baseline_large_loss']) for row in group_rows],
                ),
                'perturbed_large_loss_rate': rate(
                    [bool(row['perturbed_large_loss']) for row in group_rows],
                ),
                'large_loss_rate_change': mean(
                    [float(row['large_loss_change']) for row in group_rows],
                ),
                'mean_delta_first_positive_rank': mean(
                    [float(row['delta_first_positive_rank']) for row in group_rows],
                ),
                'mean_score_top_positive_delta': mean(
                    [
                        float(row['score_top_positive_delta'])
                        for row in group_rows
                        if row.get('score_top_positive_delta') is not None
                    ],
                ),
                'mean_teacher_student_spearman_change': mean(
                    [float(row['teacher_student_spearman_change']) for row in group_rows],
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
    output.sort(key=lambda row: (str(row['group'])))
    return output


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
        f"- perturbations: `{', '.join(summary['perturbations'])}`",
        f"- row_pairs: `{summary['cf_row_pairs']}`",
        f"- cf_rows_path: `{summary['cf_rows_path']}`",
        f"- bm25_clip_margin: `{summary['bm25_clip_margin']}`",
        '',
        '## Overall',
        '',
        '| group | rows | mean CF ΔNDCG@20 | perturbed Δ vs M6E | demotion change | large-loss change | top1 changed | mean score Δ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in summary['overall_by_perturbation']:
        lines.append(
            '| {group} | {rows} | {mean_cf_delta_ndcg20_vs_baseline:.6f} | '
            '{perturbed_mean_delta_vs_m6e_atom:.6f} | '
            '{rank1_demotion_rate_change:.6f} | {large_loss_rate_change:.6f} | '
            '{top1_changed_rate:.6f} | {mean_abs_score_delta:.6f} |'.format(**row),
        )
    lines.extend(
        [
            '',
            '## By Surface',
            '',
            '| group | rows | mean CF ΔNDCG@20 | perturbed Δ vs M6E | demotion change | large-loss change | top1 changed |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in summary['by_surface'][:80]:
        lines.append(
            '| {group} | {rows} | {mean_cf_delta_ndcg20_vs_baseline:.6f} | '
            '{perturbed_mean_delta_vs_m6e_atom:.6f} | '
            '{rank1_demotion_rate_change:.6f} | {large_loss_rate_change:.6f} | '
            '{top1_changed_rate:.6f} |'.format(**row),
        )
    lines.extend(
        [
            '',
            '## By Positive Position',
            '',
            '| group | rows | mean CF ΔNDCG@20 | Δ first positive rank | top-positive score Δ | demotion change |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in summary['by_positive_position'][:80]:
        lines.append(
            '| {group} | {rows} | {mean_cf_delta_ndcg20_vs_baseline:.6f} | '
            '{mean_delta_first_positive_rank:.6f} | '
            '{mean_score_top_positive_delta:.6f} | '
            '{rank1_demotion_rate_change:.6f} |'.format(**row),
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


def coverage_notes(
    *,
    perturbations: Sequence[str],
    scalar_ablation: str,
    bm25_clip_margin: float,
) -> list[str]:
    notes = [
        'BM25 permutation and clipping perturb the bm25_scores tensor before head scoring, so both scalar_features and base_scores see the counterfactual values.',
        'rank_permute_slate overrides only original_rank_norm/original_recip_rank/original_log_rank scalar columns; candidate order, labels, atoms, BM25, and base score are unchanged.',
        f'bm25_clip_margin uses raw BM25 top1-top2 margin threshold {bm25_clip_margin:.6f}.',
        f'all rows were scored with scalar_ablation={scalar_ablation}.',
    ]
    if 'bm25_permute_source' in perturbations:
        notes.append('bm25_permute_source shuffles complete BM25 score vectors across rows inside each bank and source_family; singleton groups are left unchanged.')
    notes.append('source metadata masking is not run because this checkpoint has no explicit source/dataset scalar or embedding input.')
    notes.append('atom source-specific mask is not run here; it requires atom-id activation dumps and MI/enrichment precomputation.')
    return notes


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    perturbations = tuple(args.perturbation or DEFAULT_PERTURBATIONS)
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
    banks: list[OodEvalBank] = []
    for root_index, root in enumerate(args.candidate_root):
        log(f'loading bank {root_index + 1}/{len(args.candidate_root)}: {root}')
        bank = load_ood_eval_bank(
            root,
            name=root_label(root),
            candidate_k=int(args.candidate_k),
            max_rows=int(args.max_rows),
            seed=int(args.seed) + root_index,
        )
        log(f'loaded bank {bank.name}: rows={bank.kept_rows}')
        banks.append(bank)
    all_margins = [
        float(value)
        for bank in banks
        for value in top_margin_tensor(bank.bm25_scores).tolist()
    ]
    bm25_clip_margin = (
        float(args.bm25_clip_margin)
        if float(args.bm25_clip_margin) > 0.0
        else quantile(all_margins, float(args.bm25_clip_margin_quantile))
    )

    all_cf_rows: list[dict[str, Any]] = []
    bank_summaries: dict[str, Any] = {}
    for bank_index, bank in enumerate(banks):
        log(f'scoring bank {bank_index + 1}/{len(banks)}: {bank.name} rows={bank.kept_rows}')
        bank_summaries[bank.name] = summarize_bank(bank)
        bm25_by_label: dict[str, torch.Tensor] = {BASELINE_LABEL: bank.bm25_scores.clone()}
        if 'bm25_permute_slate' in perturbations:
            bm25_by_label['bm25_permute_slate'] = bm25_permute_within_slate(
                bank.bm25_scores,
                seed=int(args.seed) + bank_index * 1009,
            )
        if 'bm25_permute_source' in perturbations:
            bm25_by_label['bm25_permute_source'] = bm25_permute_within_source(
                bank.bm25_scores,
                bank.source_families,
                seed=int(args.seed) + bank_index * 2003,
            )
        if 'bm25_clip_margin' in perturbations:
            bm25_by_label['bm25_clip_margin'] = bm25_clip_top_margin(
                bank.bm25_scores,
                margin=bm25_clip_margin,
            )
        rank_perm = rank_permutation_indices(
            bank.kept_rows,
            int(args.candidate_k),
            seed=int(args.seed) + bank_index * 3001,
        )
        scores_by_label = score_bank_counterfactuals(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=scalar_ablation,
            perturbations=perturbations,
            bm25_by_label=bm25_by_label,
            rank_perm=rank_perm,
        )
        all_cf_rows.extend(
            build_cf_rows_for_bank(
                bank=bank,
                scores_by_label=scores_by_label,
                perturbations=perturbations,
                candidate_k=int(args.candidate_k),
                large_loss_threshold=float(args.large_loss_threshold),
            ),
        )
        log(f'finished bank {bank.name}: cumulative_cf_pairs={len(all_cf_rows)}')

    cf_rows_path = args.output_dir / 'cf_stress_rows.jsonl'
    log(f'writing rows: {cf_rows_path}')
    write_jsonl(cf_rows_path, all_cf_rows)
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
        'scalar_ablation': scalar_ablation,
        'scalar_ablation_request': str(args.scalar_ablation),
        'delta_scale_override': args.delta_scale_override,
        'effective_delta_scale': float(head.delta_scale),
        'large_loss_threshold': float(args.large_loss_threshold),
        'perturbations': list(perturbations),
        'bm25_clip_margin': bm25_clip_margin,
        'bm25_clip_margin_quantile': float(args.bm25_clip_margin_quantile),
        'bank_summaries': bank_summaries,
        'cf_row_pairs': len(all_cf_rows),
        'cf_rows_path': str(cf_rows_path),
        'overall_by_perturbation': aggregate_rows(
            all_cf_rows,
            group_keys=('perturbation',),
        ),
        'by_surface': aggregate_rows(
            all_cf_rows,
            group_keys=('perturbation', 'surface'),
        ),
        'by_bank': aggregate_rows(
            all_cf_rows,
            group_keys=('perturbation', 'bank'),
        ),
        'by_positive_position': aggregate_rows(
            all_cf_rows,
            group_keys=('perturbation', 'positive_position_bucket'),
        ),
        'by_source_family': aggregate_rows(
            all_cf_rows,
            group_keys=('perturbation', 'source_family'),
            min_rows=25,
        ),
        'coverage_notes': coverage_notes(
            perturbations=perturbations,
            scalar_ablation=scalar_ablation,
            bm25_clip_margin=bm25_clip_margin,
        ),
        'metric_keys': list(METRIC_KEYS),
    }
    log(f'writing summary: {args.output_dir / "cf_stress_summary.json"}')
    write_json(args.output_dir / 'cf_stress_summary.json', summary)
    write_markdown(args.output_dir / 'cf_stress_summary.md', summary)
    return summary


def main() -> int:
    args = parse_args()
    summary = evaluate(args)
    print(
        json.dumps(
            {
                'elapsed_seconds': summary['elapsed_seconds'],
                'output_dir': str(args.output_dir),
                'cf_row_pairs': summary['cf_row_pairs'],
                'run_name': summary['run_name'],
                'summary_json': str(args.output_dir / 'cf_stress_summary.json'),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
