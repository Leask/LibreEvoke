#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import torch

from diffsae.scoring import sparse_dot_scores
from research_sae_m130_bm25sae_stage_b_train import (
    build_retriever,
    final_bm25_sae_scores,
)
from research_sae_p1_qasym_diagnose import (
    MiniBank,
    checkpoint_args,
    first_relevant_rank,
    fusion_config,
    load_filtered_bank,
    score_margin,
)
from research_sae_query_adapter import QueryAdapterSAE


@dataclass
class BaselineAnalysis:
    query_mask: torch.Tensor
    positive_doc_mask: torch.Tensor
    target_atom: torch.Tensor
    target_atom_valid: torch.Tensor
    final_scores: torch.Tensor
    sae_scores: torch.Tensor
    row_records: list[dict[str, Any]]
    summary: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run stage-1 query-adapter diagnostics in document order.',
    )
    parser.add_argument('--eval-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--eval-group', default='p1_gap')
    parser.add_argument('--max-rows', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--target-top-n', type=int, default=16)
    parser.add_argument('--manual-bias-boost', type=float, action='append', default=[20.0, 50.0])
    parser.add_argument('--query-k', type=int, action='append', default=[96, 128, 160, 192, 256])
    return parser.parse_args()


def stats_1d(values: Sequence[float] | torch.Tensor) -> dict[str, float]:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().float().cpu().flatten()
    else:
        tensor = torch.tensor(list(values), dtype=torch.float32)
    if tensor.numel() == 0:
        return {'max': 0.0, 'mean': 0.0, 'median': 0.0, 'min': 0.0, 'std': 0.0}
    return {
        'max': float(tensor.max()),
        'mean': float(tensor.mean()),
        'median': float(tensor.median()),
        'min': float(tensor.min()),
        'std': float(tensor.std(unbiased=False)) if tensor.numel() > 1 else 0.0,
    }


def rank_metrics(scores: torch.Tensor, labels: torch.Tensor, *, ks: Sequence[int]) -> dict[str, float]:
    order = scores.float().argsort(dim=-1, descending=True)
    sorted_relevant = labels.gather(1, order)
    total = max(1, int(labels.size(0)))
    metrics: dict[str, float] = {}
    for k in ks:
        use_k = min(int(k), int(labels.size(1)))
        metrics[f'hit@{k}'] = float((sorted_relevant[:, :use_k].sum(dim=-1) > 0.0).float().mean())
    for k in ks:
        if k not in {10, 20, 100}:
            continue
        use_k = min(int(k), int(labels.size(1)))
        window = sorted_relevant[:, :use_k] > 0.0
        first = window.float().argmax(dim=-1)
        has_hit = window.sum(dim=-1) > 0
        metrics[f'mrr@{k}'] = float(((1.0 / (first.float() + 1.0)) * has_hit.float()).sum() / total)
    return metrics


def score_changed_rows(base: torch.Tensor, other: torch.Tensor, *, threshold: float) -> int:
    return int((other - base).abs().amax(dim=-1).gt(float(threshold)).sum())


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def query_k_state(retriever: torch.nn.Module) -> dict[str, Any]:
    query_sae = retriever.query_sae
    state: dict[str, Any] = {
        'query_fixed_k': getattr(query_sae, 'fixed_k', None),
    }
    if isinstance(query_sae, QueryAdapterSAE):
        state['query_base_fixed_k'] = query_sae.base_sae.fixed_k
    return state


def set_query_k(retriever: torch.nn.Module, query_k: int) -> None:
    query_sae = retriever.query_sae
    if isinstance(query_sae, QueryAdapterSAE):
        query_sae.fixed_k = int(query_k)
        query_sae.base_sae.fixed_k = int(query_k)
        return
    if hasattr(query_sae, 'fixed_k'):
        query_sae.fixed_k = int(query_k)


def restore_query_k(retriever: torch.nn.Module, state: dict[str, Any]) -> None:
    query_sae = retriever.query_sae
    if isinstance(query_sae, QueryAdapterSAE):
        query_sae.fixed_k = state['query_fixed_k']
        query_sae.base_sae.fixed_k = state['query_base_fixed_k']
        return
    if hasattr(query_sae, 'fixed_k'):
        query_sae.fixed_k = state['query_fixed_k']


def row_summary(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    ranks = first_relevant_rank(scores, labels)
    return {
        'metrics': rank_metrics(scores, labels, ks=(1, 5, 10, 20, 100)),
        'positive_margin': stats_1d(score_margin(scores, labels)),
        'positive_rank': stats_1d(ranks.float()),
    }


def target_atom_diagnostics(
    *,
    query_activations: torch.Tensor,
    query_mask: torch.Tensor,
    positive_z: torch.Tensor,
    target_top_n: int,
    query_threshold_k: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any], list[dict[str, Any]]]:
    batch = query_activations.size(0)
    top_n = max(1, min(int(target_top_n), int(query_activations.size(1))))
    target_values, target_atoms = positive_z.topk(k=top_n, dim=-1)
    target_valid = target_values > 0.0
    gathered = query_activations.gather(1, target_atoms)
    target_rank = (query_activations.unsqueeze(1) > gathered.unsqueeze(-1)).sum(dim=-1) + 1
    threshold = query_activations.topk(k=query_threshold_k, dim=-1).values[:, -1]
    target_gap = threshold.unsqueeze(1) - gathered
    target_in_query = query_mask.gather(1, target_atoms)

    min_rank: list[float] = []
    mean_rank: list[float] = []
    min_gap: list[float] = []
    mean_gap: list[float] = []
    overlap96: list[float] = []
    overlap128: list[float] = []
    overlap256: list[float] = []
    rows: list[dict[str, Any]] = []
    first_missing = torch.full((batch,), -1, dtype=torch.long, device=query_activations.device)

    for row in range(batch):
        valid = target_valid[row]
        if not bool(valid.any()):
            rows.append({'target_valid_count': 0})
            continue
        ranks = target_rank[row, valid].float()
        gaps = target_gap[row, valid].float()
        atoms = target_atoms[row, valid]
        in_query = target_in_query[row, valid]
        missing = atoms[~in_query]
        if int(missing.numel()) > 0:
            first_missing[row] = missing[0]
        min_rank.append(float(ranks.min()))
        mean_rank.append(float(ranks.mean()))
        min_gap.append(float(gaps.min()))
        mean_gap.append(float(gaps.mean()))
        overlap96.append(float((ranks <= 96).sum()))
        overlap128.append(float((ranks <= 128).sum()))
        overlap256.append(float((ranks <= 256).sum()))
        rows.append(
            {
                'first_missing_target_atom': int(first_missing[row]),
                'target_gap_min_to_top96': float(gaps.min()),
                'target_gap_mean_to_top96': float(gaps.mean()),
                'target_overlap_at_96': int((ranks <= 96).sum()),
                'target_overlap_at_128': int((ranks <= 128).sum()),
                'target_overlap_at_256': int((ranks <= 256).sum()),
                'target_rank_mean': float(ranks.mean()),
                'target_rank_min': float(ranks.min()),
                'target_valid_count': int(valid.sum()),
            },
        )

    summary = {
        'target_gap_mean_to_top96': stats_1d(mean_gap),
        'target_gap_min_to_top96': stats_1d(min_gap),
        'target_overlap_at_96': stats_1d(overlap96),
        'target_overlap_at_128': stats_1d(overlap128),
        'target_overlap_at_256': stats_1d(overlap256),
        'target_rank_mean': stats_1d(mean_rank),
        'target_rank_min': stats_1d(min_rank),
    }
    return first_missing.cpu(), target_valid.cpu(), summary, rows


def analyze_baseline(
    *,
    retriever: torch.nn.Module,
    bank: MiniBank,
    batch_size: int,
    device: torch.device,
    fusion: dict[str, Any],
    target_top_n: int,
) -> BaselineAnalysis:
    set_query_k(retriever, 96)
    sae_chunks: list[torch.Tensor] = []
    final_chunks: list[torch.Tensor] = []
    query_masks: list[torch.Tensor] = []
    positive_masks: list[torch.Tensor] = []
    target_atoms: list[torch.Tensor] = []
    target_valid: list[torch.Tensor] = []
    row_records: list[dict[str, Any]] = []
    oracle_chunks: list[torch.Tensor] = []
    score_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, int(bank.labels.size(0)), batch_size):
            stop = min(start + batch_size, int(bank.labels.size(0)))
            query = bank.query_embeddings[start:stop].to(device)
            docs = bank.doc_embeddings[start:stop].to(device)
            labels = bank.labels[start:stop].to(device)
            out = retriever(
                query_emb=query,
                doc_embs=docs,
                feature_mode='hard',
                retrieval_mode='hard',
            )
            bm25 = bank.bm25_scores[start:stop].to(device)
            final = final_bm25_sae_scores(
                out.scores,
                bm25,
                sae_scale=fusion['sae_scale'],
                bm25_scale=fusion['bm25_scale'],
                normalize_sae=bool(fusion['normalize_sae']),
                bm25_mode=str(fusion['bm25_mode']),
            )
            relevant = labels > 0.0
            positive_z = out.docs.z.masked_fill(~relevant.unsqueeze(-1), 0.0).amax(dim=1)
            oracle_scores = sparse_dot_scores(positive_z, out.docs.z, retriever.scoring)
            local_positive = bank.positive_index[start:stop].to(device)
            local_rows = torch.arange(stop - start, device=device)
            positive_doc_mask = out.docs.mask[local_rows, local_positive] > 0.0
            query_mask = out.query.mask > 0.0

            first_missing, valid, _target_summary, target_rows = target_atom_diagnostics(
                query_activations=out.query.activations,
                query_mask=query_mask,
                positive_z=positive_z,
                target_top_n=target_top_n,
                query_threshold_k=96,
            )

            sae_chunks.append(out.scores.detach().cpu())
            final_chunks.append(final.detach().cpu())
            oracle_chunks.append(oracle_scores.detach().cpu())
            query_masks.append(query_mask.detach().cpu())
            positive_masks.append(positive_doc_mask.detach().cpu())
            target_atoms.append(first_missing)
            target_valid.append(valid.any(dim=-1))

            final_rank = first_relevant_rank(final.detach().cpu(), labels.detach().cpu())
            sae_rank = first_relevant_rank(out.scores.detach().cpu(), labels.detach().cpu())
            oracle_rank = first_relevant_rank(oracle_scores.detach().cpu(), labels.detach().cpu())
            negative_scores = final.masked_fill(relevant, -1.0e9)
            hard_negative = negative_scores.argmax(dim=-1)

            for offset in range(stop - start):
                pos_idx = int(local_positive[offset])
                neg_idx = int(hard_negative[offset])
                qz = out.query.z[offset]
                pos_z = out.docs.z[offset, pos_idx]
                neg_z = out.docs.z[offset, neg_idx]
                qmask = query_mask[offset]
                pos_mask = out.docs.mask[offset, pos_idx] > 0.0
                neg_mask = out.docs.mask[offset, neg_idx] > 0.0
                shared_pos = qmask & pos_mask
                shared_neg = qmask & neg_mask
                record = {
                    'current_final_rank': int(final_rank[offset]),
                    'current_sae_rank': int(sae_rank[offset]),
                    'oracle_rank': int(oracle_rank[offset]),
                    'query_id': bank.query_ids[start + offset],
                    'row_category': bank.row_categories[start + offset],
                    'row_id': bank.row_ids[start + offset],
                    **target_rows[offset],
                }
                row_records.append(record)
                score_rows.append(
                    {
                        'bm25_hard_negative': float(bm25[offset, neg_idx]),
                        'bm25_positive': float(bm25[offset, pos_idx]),
                        'final_hard_negative': float(final[offset, neg_idx]),
                        'final_positive': float(final[offset, pos_idx]),
                        'positive_missing_active_atoms': int((pos_mask & ~qmask).sum()),
                        'sae_hard_negative': float(out.scores[offset, neg_idx]),
                        'sae_positive': float(out.scores[offset, pos_idx]),
                        'shared_atom_contribution_hard_negative_raw': float((qz * neg_z).sum()),
                        'shared_atom_contribution_positive_raw': float((qz * pos_z).sum()),
                        'shared_atom_count_hard_negative': int(shared_neg.sum()),
                        'shared_atom_count_positive': int(shared_pos.sum()),
                    },
                )

    sae_scores = torch.cat(sae_chunks, dim=0)
    final_scores = torch.cat(final_chunks, dim=0)
    oracle_scores = torch.cat(oracle_chunks, dim=0)
    query_mask_all = torch.cat(query_masks, dim=0)
    positive_mask_all = torch.cat(positive_masks, dim=0)
    target_atom_all = torch.cat(target_atoms, dim=0)
    target_valid_all = torch.cat(target_valid, dim=0)
    labels_cpu = bank.labels
    positive_overlap = (query_mask_all & positive_mask_all).sum(dim=-1).float()
    oracle_rank = first_relevant_rank(oracle_scores, labels_cpu)

    target_summary: dict[str, Any] = {}
    for key in (
        'target_gap_mean_to_top96',
        'target_gap_min_to_top96',
        'target_overlap_at_96',
        'target_overlap_at_128',
        'target_overlap_at_256',
        'target_rank_mean',
        'target_rank_min',
    ):
        target_summary[key] = stats_1d([row[key] for row in row_records if key in row])

    summary = {
        'current_final': row_summary(final_scores, labels_cpu),
        'current_sae': row_summary(sae_scores, labels_cpu),
        'oracle_candidate_surface': {
            **row_summary(oracle_scores, labels_cpu),
            'rows_hit_at_20': int((oracle_rank <= 20).sum()),
            'rows_hit_at_100': int((oracle_rank <= 100).sum()),
        },
        'positive_doc_query_overlap': stats_1d(positive_overlap),
        'query_active_count': stats_1d(query_mask_all.sum(dim=-1).float()),
        'rows': int(labels_cpu.size(0)),
        'score_decomposition': {
            key: stats_1d([row[key] for row in score_rows])
            for key in score_rows[0]
        } if score_rows else {},
        'target_atom': target_summary,
    }
    for record, score_record in zip(row_records, score_rows):
        record.update(score_record)

    return BaselineAnalysis(
        query_mask=query_mask_all,
        positive_doc_mask=positive_mask_all,
        target_atom=target_atom_all,
        target_atom_valid=target_valid_all,
        final_scores=final_scores,
        sae_scores=sae_scores,
        row_records=row_records,
        summary=summary,
    )


def query_k_sweep(
    *,
    retriever: torch.nn.Module,
    bank: MiniBank,
    batch_size: int,
    device: torch.device,
    fusion: dict[str, Any],
    query_ks: Sequence[int],
) -> dict[str, Any]:
    original = query_k_state(retriever)
    output: dict[str, Any] = {}
    try:
        for query_k in query_ks:
            set_query_k(retriever, int(query_k))
            sae_chunks: list[torch.Tensor] = []
            final_chunks: list[torch.Tensor] = []
            overlap_chunks: list[torch.Tensor] = []
            active_count_chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for start in range(0, int(bank.labels.size(0)), batch_size):
                    stop = min(start + batch_size, int(bank.labels.size(0)))
                    out = retriever(
                        query_emb=bank.query_embeddings[start:stop].to(device),
                        doc_embs=bank.doc_embeddings[start:stop].to(device),
                        feature_mode='hard',
                        retrieval_mode='hard',
                    )
                    bm25 = bank.bm25_scores[start:stop].to(device)
                    final = final_bm25_sae_scores(
                        out.scores,
                        bm25,
                        sae_scale=fusion['sae_scale'],
                        bm25_scale=fusion['bm25_scale'],
                        normalize_sae=bool(fusion['normalize_sae']),
                        bm25_mode=str(fusion['bm25_mode']),
                    )
                    local_positive = bank.positive_index[start:stop].to(device)
                    local_rows = torch.arange(stop - start, device=device)
                    positive_doc_mask = out.docs.mask[local_rows, local_positive] > 0.0
                    query_mask = out.query.mask > 0.0
                    sae_chunks.append(out.scores.detach().cpu())
                    final_chunks.append(final.detach().cpu())
                    overlap_chunks.append((query_mask & positive_doc_mask).sum(dim=-1).detach().cpu())
                    active_count_chunks.append(query_mask.sum(dim=-1).detach().cpu())
            sae_scores = torch.cat(sae_chunks, dim=0)
            final_scores = torch.cat(final_chunks, dim=0)
            output[str(query_k)] = {
                'final': row_summary(final_scores, bank.labels),
                'positive_doc_query_overlap': stats_1d(torch.cat(overlap_chunks, dim=0).float()),
                'query_active_count': stats_1d(torch.cat(active_count_chunks, dim=0).float()),
                'sae': row_summary(sae_scores, bank.labels),
            }
    finally:
        restore_query_k(retriever, original)
    return output


def adapter_bias_parameter(retriever: torch.nn.Module) -> torch.nn.Parameter | None:
    query_sae = retriever.query_sae
    if not isinstance(query_sae, QueryAdapterSAE):
        return None
    bias = getattr(query_sae.adapter, 'bias', None)
    if isinstance(bias, torch.nn.Parameter):
        return bias
    return None


def manual_bias_probe(
    *,
    retriever: torch.nn.Module,
    bank: MiniBank,
    device: torch.device,
    fusion: dict[str, Any],
    baseline: BaselineAnalysis,
    boosts: Sequence[float],
) -> dict[str, Any]:
    bias = adapter_bias_parameter(retriever)
    if bias is None:
        return {'available': False, 'reason': 'query adapter has no bias parameter'}

    set_query_k(retriever, 96)
    output: dict[str, Any] = {'available': True, 'boosts': {}}
    labels = bank.labels
    base_final_rank = first_relevant_rank(baseline.final_scores, labels)
    base_sae_rank = first_relevant_rank(baseline.sae_scores, labels)
    for boost in boosts:
        target_entered = 0
        query_changed = 0
        overlap_increased = 0
        final_rank_improved = 0
        sae_rank_improved = 0
        final_score_changed = 0
        sae_score_changed = 0
        rows_tested = 0
        examples: list[dict[str, Any]] = []
        for row in range(int(labels.size(0))):
            atom = int(baseline.target_atom[row])
            if atom < 0:
                continue
            rows_tested += 1
            old_value = bias.data[atom].clone()
            bias.data[atom] = old_value + float(boost)
            with torch.no_grad():
                out = retriever(
                    query_emb=bank.query_embeddings[row:row + 1].to(device),
                    doc_embs=bank.doc_embeddings[row:row + 1].to(device),
                    feature_mode='hard',
                    retrieval_mode='hard',
                )
                bm25 = bank.bm25_scores[row:row + 1].to(device)
                final = final_bm25_sae_scores(
                    out.scores,
                    bm25,
                    sae_scale=fusion['sae_scale'],
                    bm25_scale=fusion['bm25_scale'],
                    normalize_sae=bool(fusion['normalize_sae']),
                    bm25_mode=str(fusion['bm25_mode']),
                )
            bias.data[atom] = old_value

            new_query_mask = (out.query.mask.detach().cpu()[0] > 0.0)
            old_query_mask = baseline.query_mask[row]
            old_overlap = int((baseline.query_mask[row] & baseline.positive_doc_mask[row]).sum())
            local_positive = int(bank.positive_index[row])
            new_positive_mask = out.docs.mask.detach().cpu()[0, local_positive] > 0.0
            new_overlap = int((new_query_mask & new_positive_mask).sum())
            new_final = final.detach().cpu()
            new_sae = out.scores.detach().cpu()
            new_final_rank = first_relevant_rank(new_final, labels[row:row + 1])[0]
            new_sae_rank = first_relevant_rank(new_sae, labels[row:row + 1])[0]

            entered = bool(new_query_mask[atom])
            changed = bool((new_query_mask != old_query_mask).any())
            target_entered += int(entered)
            query_changed += int(changed)
            overlap_increased += int(new_overlap > old_overlap)
            final_rank_improved += int(new_final_rank < base_final_rank[row])
            sae_rank_improved += int(new_sae_rank < base_sae_rank[row])
            final_score_changed += int(
                (new_final - baseline.final_scores[row:row + 1]).abs().amax() > 1.0e-4,
            )
            sae_score_changed += int(
                (new_sae - baseline.sae_scores[row:row + 1]).abs().amax() > 1.0e-4,
            )
            if len(examples) < 12:
                examples.append(
                    {
                        'atom': atom,
                        'current_final_rank': int(base_final_rank[row]),
                        'current_sae_rank': int(base_sae_rank[row]),
                        'final_rank_after': int(new_final_rank),
                        'overlap_after': new_overlap,
                        'overlap_before': old_overlap,
                        'query_changed': changed,
                        'row_id': bank.row_ids[row],
                        'sae_rank_after': int(new_sae_rank),
                        'target_entered': entered,
                    },
                )

        output['boosts'][str(boost)] = {
            'examples': examples,
            'final_rank_improved_rows': final_rank_improved,
            'final_score_changed_gt_1e-4_rows': final_score_changed,
            'positive_overlap_increased_rows': overlap_increased,
            'query_active_changed_rows': query_changed,
            'rows_tested': rows_tested,
            'sae_rank_improved_rows': sae_rank_improved,
            'sae_score_changed_gt_1e-4_rows': sae_score_changed,
            'target_entered_query_topk_rows': target_entered,
        }
    return output


def bucket_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets = {
        'A_oracle_hit100_near_threshold': 0,
        'B_oracle_hit100_query_missing': 0,
        'C_oracle_low_or_infeasible': 0,
    }
    for row in rows:
        oracle_rank = int(row['oracle_rank'])
        min_rank = float(row.get('target_rank_min') or 1.0e9)
        if oracle_rank <= 100 and min_rank <= 256:
            buckets['A_oracle_hit100_near_threshold'] += 1
        elif oracle_rank <= 100:
            buckets['B_oracle_hit100_query_missing'] += 1
        else:
            buckets['C_oracle_low_or_infeasible'] += 1
    return {
        **buckets,
        'rows': len(rows),
    }


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    retriever = build_retriever(args=checkpoint_args(args.checkpoint, payload), device=device)
    retriever.eval()
    fusion = fusion_config(payload, device)
    bank = load_filtered_bank(
        args.eval_root,
        name='eval',
        group=args.eval_group,
        candidate_k=args.candidate_k,
        max_rows=args.max_rows,
    )

    original_k = query_k_state(retriever)
    baseline = analyze_baseline(
        retriever=retriever,
        bank=bank,
        batch_size=args.batch_size,
        device=device,
        fusion=fusion,
        target_top_n=args.target_top_n,
    )
    manual_bias = manual_bias_probe(
        retriever=retriever,
        bank=bank,
        device=device,
        fusion=fusion,
        baseline=baseline,
        boosts=args.manual_bias_boost,
    )
    sweep = query_k_sweep(
        retriever=retriever,
        bank=bank,
        batch_size=args.batch_size,
        device=device,
        fusion=fusion,
        query_ks=args.query_k,
    )
    restore_query_k(retriever, original_k)

    output = {
        'checkpoint': str(args.checkpoint),
        'device': str(device),
        'eval_group': args.eval_group,
        'limits': {
            'candidate_k': args.candidate_k,
            'max_rows': args.max_rows,
            'target_top_n': args.target_top_n,
        },
        'section_3_manual_bias_sanity': manual_bias,
        'section_4_oracle_feasibility': {
            'bucket_summary': bucket_summary(baseline.row_records),
            'candidate_surface_oracle': baseline.summary['oracle_candidate_surface'],
        },
        'section_8_query_k_sweep': sweep,
        'section_11_target_atom_and_score_diagnostics': {
            'baseline': baseline.summary,
            'row_sample': baseline.row_records[:25],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({'event': 'wrote_stage1_diagnostics', 'output': str(args.output)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
