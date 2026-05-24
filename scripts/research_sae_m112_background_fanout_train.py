#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from diffsae import (
    AdaptiveTopKSAE,
    DifferentiableSparseRetriever,
    RetrievalTrainingWeights,
    SparseDotConfig,
)
from diffsae.losses import (
    k_budget_loss,
    multi_positive_cross_entropy_loss,
    reconstruction_loss,
    score_cross_entropy_loss,
    score_kl_distillation_loss,
    topk_recall_loss,
)
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    evaluate_all_groups,
    evaluate_baselines,
    evaluate_model,
    first_positive,
    rank_metrics,
    read_jsonl,
    summarize_bank,
)


DEFAULT_TRAIN_ROOT = Path(
    '/home/huoju/leask/runs/m111-full-corpus-hard-negatives'
    '/m111_m107_train_refresh',
)
DEFAULT_EVAL_ROOT = Path(
    '/home/huoju/leask/runs/m111-full-corpus-hard-negatives'
    '/m111_m97_eval_refresh',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m112-background-fanout-train-v0',
)
DEFAULT_INIT_CHECKPOINT = Path(
    '/home/huoju/leask/runs/m109-diffsae-aligned-8192k64-v1'
    '/m109_diffsae_aligned_best.pt',
)


@dataclass
class CandidateBank:
    name: str
    query_embeddings: torch.Tensor
    doc_embeddings: torch.Tensor
    labels: torch.Tensor
    dense_scores: torch.Tensor
    bm25_scores: torch.Tensor
    positive_index: torch.Tensor
    splits: list[str]
    source_families: list[str]
    row_ids: list[str]
    query_ids: list[str]
    candidate_doc_ids: list[list[str]]
    background_doc_ids: list[str]
    background_doc_embeddings: torch.Tensor
    positive_at_zero: int
    kept_rows: int
    dropped_rows: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Train the DiffSAE retriever with full-corpus-aware background '
            'negatives and fanout suppression.'
        ),
    )
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--init-checkpoint', type=Path, default=DEFAULT_INIT_CHECKPOINT)
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--background-k', type=int, default=80)
    parser.add_argument('--n-features', type=int, default=8192)
    parser.add_argument('--feature-k', type=int, default=64)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--steps', type=int, default=1600)
    parser.add_argument('--st-after', type=int, default=1280)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--lr', type=float, default=5.0e-5)
    parser.add_argument('--loss-recall', type=float, default=1.0)
    parser.add_argument('--loss-single-ce', type=float, default=0.2)
    parser.add_argument('--loss-multi-ce', type=float, default=0.7)
    parser.add_argument('--loss-teacher-kl', type=float, default=0.2)
    parser.add_argument('--loss-teacher-coverage', type=float, default=0.0)
    parser.add_argument('--teacher-coverage-k', type=int, default=20)
    parser.add_argument('--loss-reconstruction', type=float, default=0.02)
    parser.add_argument('--loss-k-budget', type=float, default=0.001)
    parser.add_argument('--loss-background-margin', type=float, default=0.5)
    parser.add_argument('--loss-background-score', type=float, default=0.0)
    parser.add_argument('--loss-background-overlap', type=float, default=0.0)
    parser.add_argument('--loss-activation-l1', type=float, default=0.0)
    parser.add_argument('--background-margin', type=float, default=0.2)
    parser.add_argument('--background-score-threshold', type=float, default=0.0)
    parser.add_argument(
        '--background-score-ramp-start',
        type=int,
        default=0,
        help='Step where background score loss starts ramping from zero.',
    )
    parser.add_argument(
        '--background-score-ramp-end',
        type=int,
        default=0,
        help='Step where background score loss reaches full weight.',
    )
    parser.add_argument(
        '--background-margin-ramp-start',
        type=int,
        default=0,
        help='Step where background margin loss starts ramping from zero.',
    )
    parser.add_argument(
        '--background-margin-ramp-end',
        type=int,
        default=0,
        help='Step where background margin loss reaches full weight.',
    )
    parser.add_argument(
        '--selection-background-top20-weight',
        type=float,
        default=0.05,
        help=(
            'Penalty per random background document in top-20 for best '
            'checkpoint selection. The default matches the historical '
            'background_top20_count / 20 behavior.'
        ),
    )
    parser.add_argument(
        '--selection-background-score-weight',
        type=float,
        default=0.01,
        help=(
            'Penalty per point of random background score mean for best '
            'checkpoint selection. Increase this when candidate ranking looks '
            'good but full-corpus postings explode.'
        ),
    )
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=1120)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--eval-every', type=int, default=200)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--eval-background-rows', type=int, default=512)
    return parser.parse_args()


def load_all_embeddings(
    path: Path,
) -> tuple[dict[str, torch.Tensor], list[str], torch.Tensor]:
    by_id: dict[str, torch.Tensor] = {}
    ids: list[str] = []
    vectors: list[torch.Tensor] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            embedding = row.get('embedding')
            if not embedding:
                continue
            row_id = str(row['id'])
            vector = torch.tensor(embedding, dtype=torch.float32)
            by_id[row_id] = vector
            ids.append(row_id)
            vectors.append(vector)
    if not vectors:
        raise ValueError(f'no document embeddings loaded from {path}')
    return by_id, ids, torch.stack(vectors)


def load_query_embedding_map(path: Path) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            embedding = row.get('embedding')
            if not embedding:
                continue
            output[str(row['id'])] = torch.tensor(embedding, dtype=torch.float32)
    return output


def load_candidate_bank(
    root: Path,
    *,
    name: str,
    candidate_k: int,
    max_rows: int,
    seed: int,
) -> CandidateBank:
    raw_rows = read_jsonl(root / 'candidate_rows.jsonl')
    rng = random.Random(seed)
    rng.shuffle(raw_rows)
    if max_rows > 0:
        raw_rows = raw_rows[:max_rows]

    doc_by_id, background_ids, background_embeddings = load_all_embeddings(
        root / 'documents.jsonl',
    )
    query_by_id = load_query_embedding_map(root / 'queries.jsonl')

    query_embeddings: list[torch.Tensor] = []
    doc_embeddings: list[torch.Tensor] = []
    labels: list[list[float]] = []
    dense_scores: list[list[float]] = []
    bm25_scores: list[list[float]] = []
    positive_indices: list[int] = []
    splits: list[str] = []
    source_families: list[str] = []
    row_ids: list[str] = []
    kept_query_ids: list[str] = []
    candidate_doc_ids: list[list[str]] = []
    positive_at_zero = 0
    dropped = {
        'no_positive': 0,
        'short_candidates': 0,
        'missing_query_embedding': 0,
        'missing_doc_embedding': 0,
        'positive_truncated': 0,
        'score_length_mismatch': 0,
    }

    for row in raw_rows:
        row_labels = [float(value) for value in row.get('labels', ())]
        positive = first_positive(row_labels)
        if positive is None:
            dropped['no_positive'] += 1
            continue
        raw_doc_ids = [str(value) for value in row.get('candidate_doc_ids', ())]
        if len(raw_doc_ids) < candidate_k:
            dropped['short_candidates'] += 1
            continue
        if positive >= candidate_k:
            dropped['positive_truncated'] += 1
            continue
        dense = row.get('dense_scores') or []
        bm25 = row.get('bm25_scores') or []
        if len(dense) < candidate_k or len(bm25) < candidate_k:
            dropped['score_length_mismatch'] += 1
            continue
        query_id = str(row['query_id'])
        query_embedding = query_by_id.get(query_id)
        if query_embedding is None:
            dropped['missing_query_embedding'] += 1
            continue
        doc_ids_k = raw_doc_ids[:candidate_k]
        missing = [doc_id for doc_id in doc_ids_k if doc_id not in doc_by_id]
        if missing:
            dropped['missing_doc_embedding'] += 1
            continue

        query_embeddings.append(query_embedding)
        doc_embeddings.append(torch.stack([doc_by_id[doc_id] for doc_id in doc_ids_k]))
        labels.append(row_labels[:candidate_k])
        dense_scores.append([float(value) for value in dense[:candidate_k]])
        bm25_scores.append([float(value) for value in bm25[:candidate_k]])
        positive_indices.append(int(positive))
        if int(positive) == 0:
            positive_at_zero += 1
        splits.append(str(row.get('split') or 'unknown'))
        source_families.append(str(row.get('source_family') or 'unknown'))
        row_ids.append(str(row.get('id') or len(row_ids)))
        kept_query_ids.append(query_id)
        candidate_doc_ids.append(doc_ids_k)

    if not query_embeddings:
        raise ValueError(f'no usable candidate rows loaded from {root}')

    return CandidateBank(
        name=name,
        query_embeddings=torch.stack(query_embeddings),
        doc_embeddings=torch.stack(doc_embeddings),
        labels=torch.tensor(labels, dtype=torch.float32),
        dense_scores=torch.tensor(dense_scores, dtype=torch.float32),
        bm25_scores=torch.tensor(bm25_scores, dtype=torch.float32),
        positive_index=torch.tensor(positive_indices, dtype=torch.long),
        splits=splits,
        source_families=source_families,
        row_ids=row_ids,
        query_ids=kept_query_ids,
        candidate_doc_ids=candidate_doc_ids,
        background_doc_ids=background_ids,
        background_doc_embeddings=background_embeddings,
        positive_at_zero=positive_at_zero,
        kept_rows=len(row_ids),
        dropped_rows=dropped,
    )


def build_retriever(
    *,
    d_model: int,
    n_features: int,
    feature_k: int,
    retrieval_k: int,
    checkpoint: Path | None,
    device: torch.device,
) -> DifferentiableSparseRetriever:
    sae = AdaptiveTopKSAE(
        d_model=d_model,
        n_features=n_features,
        fixed_k=feature_k,
        dynamic_k=False,
        k_max=max(feature_k + 1, n_features),
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        retrieval_k=retrieval_k,
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    )
    if checkpoint is not None and str(checkpoint):
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        config = payload.get('config') or {}
        expected = {
            'n_features': n_features,
            'feature_k': feature_k,
        }
        actual = {
            'n_features': int(config.get('n_features') or n_features),
            'feature_k': int(config.get('feature_k') or feature_k),
        }
        if expected != actual:
            raise ValueError(
                f'checkpoint shape mismatch: expected {expected}, got {actual}',
            )
        retriever.load_state_dict(payload['model'])
    return retriever.to(device)


def sample_background(
    bank: CandidateBank,
    *,
    batch_size: int,
    background_k: int,
    device: torch.device,
) -> torch.Tensor:
    if background_k <= 0:
        raise ValueError('background_k must be positive')
    indices = torch.randint(
        0,
        bank.background_doc_embeddings.shape[0],
        (batch_size, background_k),
    )
    return bank.background_doc_embeddings[indices].to(device)


def expanded_batch(
    bank: CandidateBank,
    rows: torch.Tensor,
    *,
    background_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    query_emb = bank.query_embeddings[rows].to(device)
    candidate_docs = bank.doc_embeddings[rows].to(device)
    labels = bank.labels[rows].to(device)
    teacher_scores = bank.dense_scores[rows].to(device)
    if background_k <= 0:
        return query_emb, candidate_docs, labels, teacher_scores

    background_docs = sample_background(
        bank,
        batch_size=int(rows.numel()),
        background_k=background_k,
        device=device,
    )
    background_labels = torch.zeros(
        (int(rows.numel()), background_k),
        dtype=labels.dtype,
        device=device,
    )
    # Random full-corpus negatives should not receive teacher mass. Dense
    # near-misses are already explicit M111 candidates.
    background_teacher = torch.zeros_like(background_labels)
    return (
        query_emb,
        torch.cat([candidate_docs, background_docs], dim=1),
        torch.cat([labels, background_labels], dim=1),
        torch.cat([teacher_scores, background_teacher], dim=1),
    )


def training_step(
    retriever: DifferentiableSparseRetriever,
    *,
    query_emb: torch.Tensor,
    doc_embs: torch.Tensor,
    relevant: torch.Tensor,
    positive_index: torch.Tensor,
    teacher_scores: torch.Tensor,
    candidate_k: int,
    background_margin: float,
    tau_features: float,
    tau_docs: float,
    feature_mode: str,
    retrieval_mode: str,
    weights: RetrievalTrainingWeights,
    target_mean_feature_k: float,
    ce_temperature: float,
    distill_temperature: float,
    loss_background_margin: float,
    loss_background_score: float,
    loss_background_overlap: float,
    loss_activation_l1: float,
    loss_teacher_coverage: float,
    teacher_coverage_k: int,
    background_score_threshold: float,
) -> dict[str, torch.Tensor]:
    query_target = query_emb.unsqueeze(0) if query_emb.ndim == 1 else query_emb
    doc_target = doc_embs
    if doc_target.ndim == 2:
        doc_target = doc_target.unsqueeze(0).expand(query_target.size(0), -1, -1)

    out = retriever(
        query_emb=query_emb,
        doc_embs=doc_embs,
        feature_mode=feature_mode,  # type: ignore[arg-type]
        retrieval_mode=retrieval_mode,  # type: ignore[arg-type]
        tau_features=tau_features,
        tau_docs=tau_docs,
    )

    total = torch.zeros((), dtype=out.scores.dtype, device=out.scores.device)
    logs: dict[str, torch.Tensor] = {
        'mean_doc_k': out.docs.k.detach().mean(),
        'mean_query_k': out.query.k.detach().mean(),
        'mean_retrieval_mass': out.retrieval_mask.detach().sum(dim=-1).mean(),
    }

    if weights.recall:
        loss = topk_recall_loss(out.retrieval_mask, relevant)
        total = total + weights.recall * loss
        logs['loss_recall'] = loss.detach()

    if weights.single_positive_ce:
        loss = score_cross_entropy_loss(
            out.scores,
            positive_index,
            temperature=ce_temperature,
        )
        total = total + weights.single_positive_ce * loss
        logs['loss_single_positive_ce'] = loss.detach()

    if weights.multi_positive_ce:
        loss = multi_positive_cross_entropy_loss(
            out.scores,
            relevant,
            temperature=ce_temperature,
        )
        total = total + weights.multi_positive_ce * loss
        logs['loss_multi_positive_ce'] = loss.detach()

    if weights.teacher_kl:
        loss = score_kl_distillation_loss(
            out.scores,
            teacher_scores,
            temperature=distill_temperature,
        )
        total = total + weights.teacher_kl * loss
        logs['loss_teacher_kl'] = loss.detach()

    if loss_teacher_coverage:
        candidate_scores = teacher_scores[:, :candidate_k]
        coverage_k = min(max(1, teacher_coverage_k), candidate_k)
        teacher_indices = candidate_scores.topk(
            coverage_k,
            dim=-1,
        ).indices
        teacher_targets = torch.zeros_like(out.scores)
        teacher_targets.scatter_(1, teacher_indices, 1.0)
        # Dense-neighborhood coverage protects semantic near misses that may
        # not be qrel positives but are important for Recall@100. It is kept
        # separate from teacher KL: KL shapes scores, while this term requires
        # the sparse retriever to actually place teacher-neighborhood documents
        # into its differentiable retrieval frontier.
        loss = topk_recall_loss(out.retrieval_mask, teacher_targets)
        total = total + loss_teacher_coverage * loss
        coverage_mass = (out.retrieval_mask * teacher_targets).sum(dim=-1)
        retrieval_mass = out.retrieval_mask.sum(dim=-1).clamp_min(1.0e-8)
        logs['loss_teacher_coverage'] = loss.detach()
        logs['teacher_coverage_hit_probability'] = (
            coverage_mass / retrieval_mass
        ).detach().mean()

    if weights.reconstruction:
        query_recon = retriever.query_sae.reconstruct(out.query.z)
        doc_recon = retriever.doc_sae.reconstruct(
            out.docs.z.reshape(-1, out.docs.z.size(-1)),
        )
        doc_recon = doc_recon.reshape_as(doc_target)
        loss = (
            reconstruction_loss(query_target, query_recon)
            + reconstruction_loss(doc_target, doc_recon)
        )
        total = total + weights.reconstruction * loss
        logs['loss_reconstruction'] = loss.detach()

    if weights.k_budget:
        loss = (
            k_budget_loss(out.query.k, target_mean_k=target_mean_feature_k)
            + k_budget_loss(out.docs.k, target_mean_k=target_mean_feature_k)
        )
        total = total + weights.k_budget * loss
        logs['loss_k_budget'] = loss.detach()

    if doc_embs.shape[1] > candidate_k:
        positive_scores = out.scores.gather(1, positive_index.unsqueeze(1))
        background_scores = out.scores[:, candidate_k:]
        logs['background_above_positive_rate'] = (
            background_scores >= positive_scores
        ).float().detach().mean()
        logs['background_score_mean'] = background_scores.detach().mean()
        logs['background_score_max'] = background_scores.detach().amax()

        if loss_background_margin:
            loss = F.relu(
                background_scores - positive_scores + background_margin,
            ).mean()
            total = total + loss_background_margin * loss
            logs['loss_background_margin'] = loss.detach()

        if loss_background_score:
            # Absolute background score mass is a closer proxy for full-corpus
            # fanout than only comparing each background doc against the
            # positive. A background doc below the positive can still open many
            # postings and pollute the sparse index frontier.
            loss = F.softplus(
                background_scores - float(background_score_threshold),
            ).mean()
            total = total + loss_background_score * loss
            logs['loss_background_score'] = loss.detach()

        if loss_background_overlap:
            # Approximate posting fanout by counting query atoms that also fire
            # on random background documents. This is deliberately independent
            # of ranking labels, because high-DF atoms can hurt index traversal
            # even when candidate-set ranking still looks good.
            query_mask = out.query.mask
            background_doc_mask = out.docs.mask[:, candidate_k:, :]
            overlap = (query_mask[:, None, :] * background_doc_mask).sum(dim=-1)
            loss = overlap.mean() / max(1.0, float(target_mean_feature_k))
            total = total + loss_background_overlap * loss
            logs['loss_background_overlap'] = loss.detach()
            logs['background_atom_overlap'] = overlap.detach().mean()

    if loss_activation_l1:
        loss = out.query.z.abs().mean() + out.docs.z.abs().mean()
        total = total + loss_activation_l1 * loss
        logs['loss_activation_l1'] = loss.detach()

    logs['loss'] = total
    return logs


def ramp_weight(
    *,
    base_weight: float,
    step: int,
    start: int,
    end: int,
) -> float:
    if base_weight == 0.0:
        return 0.0
    if start <= 0 and end <= 0:
        return float(base_weight)
    if step < start:
        return 0.0
    if end <= start:
        return float(base_weight)
    progress = min(1.0, max(0.0, (step - start) / float(end - start)))
    return float(base_weight) * progress


def background_diagnostics(
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    rows: torch.Tensor,
    *,
    candidate_k: int,
    background_k: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    if background_k <= 0 or int(rows.numel()) == 0:
        return {}
    retriever.eval()
    above_rates: list[torch.Tensor] = []
    score_maxes: list[torch.Tensor] = []
    score_means: list[torch.Tensor] = []
    top10_bg_counts: list[torch.Tensor] = []
    top20_bg_counts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), batch_size):
            batch_rows = rows[start: start + batch_size]
            query_emb, doc_embs, _labels, _teacher_scores = expanded_batch(
                bank,
                batch_rows,
                background_k=background_k,
                device=device,
            )
            out = retriever(
                query_emb=query_emb,
                doc_embs=doc_embs,
                feature_mode='hard',
                retrieval_mode='hard',
            )
            positive_index = bank.positive_index[batch_rows].to(device)
            positive_scores = out.scores.gather(1, positive_index.unsqueeze(1))
            background_scores = out.scores[:, candidate_k:]
            above_rates.append((background_scores >= positive_scores).float().cpu())
            score_maxes.append(background_scores.detach().amax(dim=1).cpu())
            score_means.append(background_scores.detach().mean(dim=1).cpu())
            order = out.scores.argsort(dim=-1, descending=True)
            top10_bg_counts.append((order[:, :10] >= candidate_k).float().sum(dim=1).cpu())
            top20_bg_counts.append((order[:, :20] >= candidate_k).float().sum(dim=1).cpu())
    retriever.train()
    return {
        'background_above_positive_rate': float(torch.cat(above_rates).mean()),
        'background_score_max': float(torch.cat(score_maxes).mean()),
        'background_score_mean': float(torch.cat(score_means).mean()),
        'background_top10_count': float(torch.cat(top10_bg_counts).mean()),
        'background_top20_count': float(torch.cat(top20_bg_counts).mean()),
    }


def tensor_logs_to_float(logs: dict[str, torch.Tensor]) -> dict[str, float]:
    return {
        key: float(value.detach().cpu())
        for key, value in logs.items()
    }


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
        candidate_k=args.candidate_k,
        max_rows=args.max_train_rows,
        seed=args.seed,
    )
    eval_bank = load_candidate_bank(
        args.eval_root,
        name='eval',
        candidate_k=args.candidate_k,
        max_rows=args.max_eval_rows,
        seed=args.seed + 1,
    )
    d_model = int(train.query_embeddings.shape[1])
    if d_model != int(eval_bank.query_embeddings.shape[1]):
        raise ValueError('train/eval embedding dimensions differ')

    retriever = build_retriever(
        d_model=d_model,
        n_features=args.n_features,
        feature_k=args.feature_k,
        retrieval_k=args.retrieval_k,
        checkpoint=args.init_checkpoint,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        retriever.parameters(),
        lr=args.lr,
        weight_decay=1.0e-4,
    )
    weights = RetrievalTrainingWeights(
        recall=args.loss_recall,
        single_positive_ce=args.loss_single_ce,
        multi_positive_ce=args.loss_multi_ce,
        teacher_kl=args.loss_teacher_kl,
        reconstruction=args.loss_reconstruction,
        k_budget=args.loss_k_budget,
    )

    train_rows = torch.arange(train.kept_rows, dtype=torch.long)
    eval_rows = torch.arange(eval_bank.kept_rows, dtype=torch.long)
    eval_diag_rows = eval_rows
    if args.eval_background_rows > 0 and eval_diag_rows.numel() > args.eval_background_rows:
        eval_diag_rows = eval_diag_rows[
            torch.randperm(eval_diag_rows.numel())[: args.eval_background_rows]
        ]

    best_metric = -1.0
    best_payload: dict[str, Any] | None = None
    best_path = args.output_dir / 'm112_background_fanout_best.pt'
    final_path = args.output_dir / 'm112_background_fanout_final.pt'
    events_path = args.output_dir / 'events.jsonl'

    initial_eval = evaluate_all_groups(
        retriever,
        eval_bank,
        batch_size=args.batch_size,
        device=device,
    )
    initial = {
        'background_diagnostics': background_diagnostics(
            retriever,
            eval_bank,
            eval_diag_rows,
            candidate_k=args.candidate_k,
            background_k=args.background_k,
            batch_size=args.batch_size,
            device=device,
        ),
        'elapsed_seconds': time.perf_counter() - started,
        'eval': initial_eval,
        'event': 'initial',
        'train': evaluate_all_groups(
            retriever,
            train,
            batch_size=args.batch_size,
            device=device,
        ),
    }
    with events_path.open('w', encoding='utf-8') as handle:
        handle.write(json.dumps(initial, sort_keys=True) + '\n')
    print(json.dumps(initial, sort_keys=True), flush=True)

    last_logs: dict[str, float] = {}
    for step in range(1, args.steps + 1):
        positions = train_rows[
            torch.randint(0, train_rows.numel(), (args.batch_size,))
        ]
        progress = step / max(1, args.steps)
        tau = 0.35 + (1.0 - 0.35) * (1.0 - progress)
        mode = 'soft' if step < args.st_after else 'straight_through'
        query_emb, doc_embs, labels, teacher_scores = expanded_batch(
            train,
            positions,
            background_k=args.background_k,
            device=device,
        )
        logs = training_step(
            retriever,
            query_emb=query_emb,
            doc_embs=doc_embs,
            relevant=labels,
            positive_index=train.positive_index[positions].to(device),
            teacher_scores=teacher_scores,
            candidate_k=args.candidate_k,
            background_margin=args.background_margin,
            tau_features=tau,
            tau_docs=tau,
            feature_mode=mode,
            retrieval_mode=mode,
            weights=weights,
            target_mean_feature_k=float(args.feature_k),
            ce_temperature=args.ce_temperature,
            distill_temperature=args.distill_temperature,
            loss_background_margin=ramp_weight(
                base_weight=args.loss_background_margin,
                step=step,
                start=args.background_margin_ramp_start,
                end=args.background_margin_ramp_end,
            ),
            loss_background_score=ramp_weight(
                base_weight=args.loss_background_score,
                step=step,
                start=args.background_score_ramp_start,
                end=args.background_score_ramp_end,
            ),
            loss_background_overlap=args.loss_background_overlap,
            loss_activation_l1=args.loss_activation_l1,
            loss_teacher_coverage=args.loss_teacher_coverage,
            teacher_coverage_k=args.teacher_coverage_k,
            background_score_threshold=args.background_score_threshold,
        )
        last_logs = {
            **tensor_logs_to_float(logs),
            'effective_loss_background_margin': ramp_weight(
                base_weight=args.loss_background_margin,
                step=step,
                start=args.background_margin_ramp_start,
                end=args.background_margin_ramp_end,
            ),
            'effective_loss_background_score': ramp_weight(
                base_weight=args.loss_background_score,
                step=step,
                start=args.background_score_ramp_start,
                end=args.background_score_ramp_end,
            ),
        }
        optimizer.zero_grad(set_to_none=True)
        logs['loss'].backward()
        torch.nn.utils.clip_grad_norm_(retriever.parameters(), 1.0)
        optimizer.step()

        should_eval = (
            step == 1
            or step == args.steps
            or (args.eval_every > 0 and step % args.eval_every == 0)
        )
        if not should_eval:
            continue

        eval_groups = evaluate_all_groups(
            retriever,
            eval_bank,
            batch_size=args.batch_size,
            device=device,
        )
        train_metrics = {
            'all': {
                'model': evaluate_model(
                    retriever,
                    train,
                    train_rows,
                    batch_size=args.batch_size,
                    device=device,
                ),
                **evaluate_baselines(train, train_rows),
                'rows': int(train_rows.numel()),
            },
        }
        bg_diag = background_diagnostics(
            retriever,
            eval_bank,
            eval_diag_rows,
            candidate_k=args.candidate_k,
            background_k=args.background_k,
            batch_size=args.batch_size,
            device=device,
        )
        candidate_metric = (
            eval_groups['all']['model']['mrr@10']
            + eval_groups['all']['model']['hit@10']
        )
        background_penalty = (
            args.selection_background_top20_weight
            * bg_diag.get('background_top20_count', 0.0)
        )
        background_penalty += (
            args.selection_background_score_weight
            * bg_diag.get('background_score_mean', 0.0)
        )
        metric = float(candidate_metric - background_penalty)
        event = {
            'background_diagnostics': bg_diag,
            'elapsed_seconds': time.perf_counter() - started,
            'eval': eval_groups,
            'event': 'eval',
            'last_logs': last_logs,
            'mode': mode,
            'selection_metric': metric,
            'step': step,
            'tau': tau,
            'train': train_metrics,
        }
        with events_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(event, sort_keys=True) + '\n')
        print(json.dumps(event, sort_keys=True), flush=True)
        if metric > best_metric:
            best_metric = metric
            best_payload = event
            torch.save(
                {
                    'best_event': event,
                    'config': {
                        **vars(args),
                        'd_model': d_model,
                    },
                    'eval_summary': summarize_bank(eval_bank),
                    'model': retriever.state_dict(),
                    'train_summary': summarize_bank(train),
                },
                best_path,
            )

    final_payload = {
        'best': best_payload,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'elapsed_seconds': time.perf_counter() - started,
        'eval_summary': summarize_bank(eval_bank),
        'last_logs': last_logs,
        'train_summary': summarize_bank(train),
    }
    torch.save(
        {
            'best_event': best_payload,
            'config': {
                **vars(args),
                'd_model': d_model,
            },
            'eval_summary': summarize_bank(eval_bank),
            'model': retriever.state_dict(),
            'train_summary': summarize_bank(train),
        },
        final_path,
    )
    final_payload['final_path'] = str(final_path)
    write_json(args.output_dir / 'm112_background_fanout_summary.json', final_payload)
    print(json.dumps(final_payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
