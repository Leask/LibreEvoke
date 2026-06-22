#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from diffsae import AdaptiveTopKSAE, DifferentiableSparseRetriever, SparseDotConfig
from diffsae.losses import (
    multi_positive_cross_entropy_loss,
    score_cross_entropy_loss,
    score_kl_distillation_loss,
    topk_recall_loss,
)
from diffsae.scoring import sparse_dot_scores
from diffsae.topk import hard_topk_mask, topk_mask
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    evaluate_baselines,
    group_indices,
    load_candidate_bank,
    rank_metrics,
    summarize_bank,
)


DEFAULT_MODEL_ROOT = Path('/home/adam/src/psql_bm25s-dev-models')
DEFAULT_DATA_ROOT = Path('/home/adam/src/psql_bm25s-dev-data/m190')
DEFAULT_RUN_ROOT = Path('/home/adam/src/psql_bm25s-dev-runs')
DEFAULT_CHECKPOINT = (
    DEFAULT_MODEL_ROOT
    / 'ii42-m190-m150-fusionnorm-strictscale-v1'
    / 'bm25sae_stageb_best.pt'
)
DEFAULT_TRAIN_ROOT = (
    DEFAULT_DATA_ROOT / 'ii42-m190-m150-fusionnorm-strictscale-v1-candidate-rows'
)
DEFAULT_EVAL_ROOT = (
    DEFAULT_DATA_ROOT / 'ii42-m190-m150-fusionnorm-strictscale-v1-eval-candidate-rows'
)
DEFAULT_OUTPUT_DIR = DEFAULT_RUN_ROOT / 'ii42-m310-diff-latent-query-pilot-v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Pilot differentiable latent-BM25 training for the M310B scoring '
            'contract over M190 candidate rows.'
        ),
    )
    parser.add_argument('--train-root', type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--doc-active-k', type=int, default=64)
    parser.add_argument('--latent-query-k3', type=float, default=8.0)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--latent-weight', type=float, default=0.35)
    parser.add_argument(
        '--training-score-mode',
        choices=('raw', 'additive_minmax', 'zscore', 'hybrid_zscore_additive'),
        default='raw',
        help=(
            'Score surface used for retrieval-gate and primary ranking losses. '
            'raw is bm25 + latent_weight * latent. additive_minmax is '
            'latent_minmax + additive_bm25_weight * bm25_minmax. zscore is '
            'latent_z + zscore_bm25_weight * bm25_z. hybrid uses zscore as '
            'the primary surface and enables explicit additive auxiliaries.'
        ),
    )
    parser.add_argument('--zscore-bm25-weight', type=float, default=0.40)
    parser.add_argument('--additive-bm25-weight', type=float, default=0.35)
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--st-after', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=2.0e-5)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument(
        '--idf-doc-limit',
        type=int,
        default=0,
        help='Maximum train-root documents to use for SAE atom IDF. 0 means all.',
    )
    parser.add_argument('--idf-batch-size', type=int, default=1024)
    parser.add_argument('--loss-recall', type=float, default=1.0)
    parser.add_argument('--loss-single-ce', type=float, default=0.15)
    parser.add_argument('--loss-multi-ce', type=float, default=0.85)
    parser.add_argument('--loss-teacher-kl', type=float, default=0.15)
    parser.add_argument('--loss-latent-multi-ce', type=float, default=0.10)
    parser.add_argument('--loss-zscore-multi-ce', type=float, default=0.0)
    parser.add_argument('--loss-additive-multi-ce', type=float, default=0.0)
    parser.add_argument('--loss-zscore-teacher-kl', type=float, default=0.0)
    parser.add_argument('--loss-additive-teacher-kl', type=float, default=0.0)
    parser.add_argument(
        '--selection-source',
        default='training_score',
        help='Evaluation source to use for best checkpoint selection.',
    )
    parser.add_argument('--ce-temperature', type=float, default=0.2)
    parser.add_argument('--distill-temperature', type=float, default=1.0)
    parser.add_argument('--feature-topk-impl', default='sigmoid')
    parser.add_argument('--retrieval-topk-impl', default='sigmoid')
    parser.add_argument('--seed', type=int, default=3101)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-doc-sae', action='store_true')
    parser.add_argument('--save-every-eval', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def make_sae(*, d_model: int, n_features: int, feature_k: int) -> AdaptiveTopKSAE:
    return AdaptiveTopKSAE(
        d_model=d_model,
        n_features=n_features,
        fixed_k=feature_k,
        dynamic_k=False,
        k_max=max(feature_k + 1, n_features),
    )


def load_retriever_for_training(
    checkpoint: Path,
    *,
    device: torch.device,
    train_doc_sae: bool,
) -> tuple[DifferentiableSparseRetriever, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    state = payload['model']
    d_model = int(
        config.get('d_model')
        or config.get('input_dim')
        or state['query_sae.encoder.weight'].shape[1],
    )
    n_features = int(
        config.get('n_features')
        or state['query_sae.encoder.weight'].shape[0],
    )
    feature_k = int(config.get('feature_k') or 96)
    config = dict(config)
    config.update({
        'd_model': d_model,
        'feature_k': feature_k,
        'n_features': n_features,
    })
    query_sae = make_sae(
        d_model=d_model,
        n_features=n_features,
        feature_k=feature_k,
    )
    doc_sae = make_sae(
        d_model=d_model,
        n_features=n_features,
        feature_k=feature_k,
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=query_sae,
        doc_sae=doc_sae,
        retrieval_k=int(config.get('retrieval_k') or 10),
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    )
    retriever.load_state_dict(state)
    if not train_doc_sae:
        for parameter in retriever.doc_sae.parameters():
            parameter.requires_grad_(False)
    retriever.to(device)
    return retriever, config


def query_tf(query_value: torch.Tensor, *, k3: float) -> torch.Tensor:
    value = query_value.clamp_min(0.0)
    return (value * (float(k3) + 1.0)) / (value + float(k3)).clamp_min(1.0e-9)


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    lo = scores.amin(dim=-1, keepdim=True)
    hi = scores.amax(dim=-1, keepdim=True)
    return (scores - lo) / (hi - lo).clamp_min(1.0e-8)


def row_zscore(scores: torch.Tensor) -> torch.Tensor:
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, keepdim=True, unbiased=False)
    return (scores - mean) / std.clamp_min(1.0e-6)


def fusion_score_surfaces(
    *,
    latent_scores: torch.Tensor,
    bm25_scores: torch.Tensor,
    raw_scores: torch.Tensor,
    zscore_bm25_weight: float,
    additive_bm25_weight: float,
) -> dict[str, torch.Tensor]:
    additive = row_minmax(latent_scores) + float(additive_bm25_weight) * row_minmax(
        bm25_scores,
    )
    zscore = row_zscore(latent_scores) + float(zscore_bm25_weight) * row_zscore(
        bm25_scores,
    )
    return {
        'additive_minmax': additive,
        'raw': raw_scores,
        'zscore': zscore,
    }


def select_training_scores(
    surfaces: dict[str, torch.Tensor],
    *,
    mode: str,
) -> torch.Tensor:
    if mode == 'hybrid_zscore_additive':
        return surfaces['zscore']
    return surfaces[mode]


def bm25_idf_tensor(df: torch.Tensor, *, doc_count: int) -> torch.Tensor:
    df_f = df.to(torch.float32)
    total = torch.tensor(float(doc_count), dtype=torch.float32)
    return torch.log1p((total - df_f + 0.5) / (df_f + 0.5))


@torch.no_grad()
def estimate_sae_idf(
    *,
    retriever: DifferentiableSparseRetriever,
    documents_path: Path,
    expected_dim: int,
    n_features: int,
    active_k: int,
    batch_size: int,
    limit: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    counts = torch.zeros(n_features, dtype=torch.long)
    batch: list[torch.Tensor] = []
    docs_seen = 0

    def flush() -> None:
        nonlocal batch, docs_seen
        if not batch:
            return
        matrix = torch.stack(batch).to(device)
        encoded = retriever.doc_sae.encode(matrix, mode='hard')
        mask = hard_topk_mask(encoded.z, active_k).to(dtype=torch.bool)
        counts.add_(mask.sum(dim=0).cpu().to(torch.long))
        docs_seen += int(matrix.size(0))
        batch = []

    was_training = retriever.training
    retriever.eval()
    for row in read_jsonl(documents_path):
        embedding = row.get('embedding')
        if not isinstance(embedding, list) or len(embedding) != expected_dim:
            continue
        batch.append(torch.tensor(embedding, dtype=torch.float32))
        if len(batch) >= batch_size:
            flush()
        if limit > 0 and docs_seen + len(batch) >= limit:
            flush()
            break
    flush()
    retriever.train(was_training)
    if docs_seen <= 0:
        raise ValueError(f'no documents read for IDF estimation: {documents_path}')
    idf = bm25_idf_tensor(counts, doc_count=docs_seen)
    nonzero = int((counts > 0).sum().item())
    stats = {
        'documents_path': str(documents_path),
        'doc_count': docs_seen,
        'nonzero_features': nonzero,
        'active_k': int(active_k),
        'idf_min': float(idf.min()),
        'idf_mean': float(idf.mean()),
        'idf_max': float(idf.max()),
        'df_top10': [
            {'feature': int(index), 'df': int(value)}
            for value, index in zip(*torch.topk(counts, k=min(10, counts.numel())))
        ],
    }
    return idf, stats


def latent_forward(
    retriever: DifferentiableSparseRetriever,
    *,
    query_emb: torch.Tensor,
    doc_embs: torch.Tensor,
    bm25_scores: torch.Tensor,
    idf: torch.Tensor,
    query_active_k: int,
    doc_active_k: int,
    latent_query_k3: float,
    bm25_weight: float,
    latent_weight: float,
    feature_mode: str,
    doc_feature_mode: str,
    retrieval_mode: str,
    tau_features: float,
    tau_docs: float,
    feature_topk_impl: str,
    retrieval_topk_impl: str,
) -> dict[str, torch.Tensor]:
    if query_emb.ndim == 1:
        query_emb = query_emb.unsqueeze(0)
    batch, candidates, dim = doc_embs.shape
    query = retriever.query_sae.encode(
        query_emb,
        mode=feature_mode,
        tau=tau_features,
        topk_impl=feature_topk_impl,
    )
    flat_docs = doc_embs.reshape(batch * candidates, dim)
    docs_raw = retriever.doc_sae.encode(
        flat_docs,
        mode=doc_feature_mode,
        tau=tau_features,
        topk_impl=feature_topk_impl,
    )
    doc_z = docs_raw.z.reshape(batch, candidates, -1)
    q_norm = F.normalize(query.z, dim=-1, eps=1.0e-8)
    d_norm = F.normalize(doc_z, dim=-1, eps=1.0e-8)
    q_clip = topk_mask(
        q_norm,
        query_active_k,
        mode=feature_mode,
        tau=tau_features,
        impl=feature_topk_impl,
    )
    d_clip = topk_mask(
        d_norm,
        doc_active_k,
        mode=doc_feature_mode,
        tau=tau_features,
        impl=feature_topk_impl,
    )
    q_values = q_norm * q_clip
    doc_presence = d_clip
    q_terms = query_tf(q_values, k3=latent_query_k3) * idf.to(
        device=q_values.device,
        dtype=q_values.dtype,
    )
    latent_scores = torch.einsum('bf,bcf->bc', q_terms, doc_presence)
    fused_scores = float(bm25_weight) * bm25_scores + float(latent_weight) * latent_scores
    sparse_dot = sparse_dot_scores(q_values, d_norm * d_clip, retriever.scoring)
    retrieval_mask = topk_mask(
        fused_scores,
        retriever.retrieval_k,
        mode=retrieval_mode,
        tau=tau_docs,
        impl=retrieval_topk_impl,
    )
    return {
        'latent_scores': latent_scores,
        'fused_scores': fused_scores,
        'sparse_dot_scores': sparse_dot,
        'retrieval_mask': retrieval_mask,
        'query_mass': q_clip.sum(dim=-1),
        'doc_mass': d_clip.sum(dim=-1).mean(dim=-1),
    }


def evaluate_latent_model(
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    rows: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    idf: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, dict[str, float]]:
    retriever.eval()
    latent_chunks: list[torch.Tensor] = []
    fused_chunks: list[torch.Tensor] = []
    sparse_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), batch_size):
            batch_rows = rows[start: start + batch_size]
            out = latent_forward(
                retriever,
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                bm25_scores=bank.bm25_scores[batch_rows].to(device),
                idf=idf,
                query_active_k=args.query_active_k,
                doc_active_k=args.doc_active_k,
                latent_query_k3=args.latent_query_k3,
                bm25_weight=args.bm25_weight,
                latent_weight=args.latent_weight,
                feature_mode='hard',
                doc_feature_mode='hard',
                retrieval_mode='hard',
                tau_features=1.0,
                tau_docs=1.0,
                feature_topk_impl=args.feature_topk_impl,
                retrieval_topk_impl=args.retrieval_topk_impl,
            )
            latent_chunks.append(out['latent_scores'].detach().cpu())
            fused_chunks.append(out['fused_scores'].detach().cpu())
            sparse_chunks.append(out['sparse_dot_scores'].detach().cpu())
    retriever.train()
    labels = bank.labels[rows]
    latent = torch.cat(latent_chunks, dim=0)
    fused = torch.cat(fused_chunks, dim=0)
    sparse_dot = torch.cat(sparse_chunks, dim=0)
    surfaces = fusion_score_surfaces(
        latent_scores=latent,
        bm25_scores=bank.bm25_scores[rows],
        raw_scores=fused,
        zscore_bm25_weight=args.zscore_bm25_weight,
        additive_bm25_weight=args.additive_bm25_weight,
    )
    training_scores = select_training_scores(
        surfaces,
        mode=args.training_score_mode,
    )
    z_label = str(args.zscore_bm25_weight).replace('.', 'p')
    add_label = str(args.additive_bm25_weight).replace('.', 'p')
    return {
        'latent': rank_metrics(latent, labels),
        'bm25_latent': rank_metrics(fused, labels),
        f'latent_minmax_plus_bm25_w{add_label}': rank_metrics(
            surfaces['additive_minmax'],
            labels,
        ),
        f'latent_zscore_plus_bm25_w{z_label}': rank_metrics(
            surfaces['zscore'],
            labels,
        ),
        'sparse_dot_clipped': rank_metrics(sparse_dot, labels),
        'training_score': rank_metrics(training_scores, labels),
    }


def evaluate_all_groups(
    retriever: DifferentiableSparseRetriever,
    bank: CandidateBank,
    *,
    batch_size: int,
    device: torch.device,
    idf: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for group, rows in group_indices(bank).items():
        output[group] = {
            **evaluate_latent_model(
                retriever,
                bank,
                rows,
                batch_size=batch_size,
                device=device,
                idf=idf,
                args=args,
            ),
            **evaluate_baselines(bank, rows),
            'rows': int(rows.numel()),
        }
    return output


def selection_metric(groups: dict[str, Any]) -> float:
    raise RuntimeError('selection_metric requires args; use selection_metric_for_args')


def selection_metric_for_args(groups: dict[str, Any], args: argparse.Namespace) -> float:
    source = str(args.selection_source)
    metrics = groups['all'].get(source)
    if not isinstance(metrics, dict):
        available = ', '.join(sorted(str(key) for key in groups['all']))
        raise ValueError(f'unknown selection source {source!r}; available: {available}')
    return float(metrics['hit@10']) + float(metrics['mrr@10'])


def flatten_numeric_metrics(payload: dict[str, Any], *, prefix: str = '') -> dict[str, float]:
    output: dict[str, float] = {}
    for key, value in payload.items():
        name = f'{prefix}/{key}' if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            output[name] = float(value)
        elif isinstance(value, dict):
            output.update(flatten_numeric_metrics(value, prefix=name))
    return output


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    retriever: DifferentiableSparseRetriever,
    event: dict[str, Any],
    idf: torch.Tensor,
    idf_stats: dict[str, Any],
    train: CandidateBank,
    eval_bank: CandidateBank,
) -> dict[str, Any]:
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update({
        'model_family': 'm310_diff_latent_bm25',
        'stage': 'query_side_latent_bm25_candidate_pilot',
    })
    return {
        'best_event': event,
        'config': config,
        'idf': idf.detach().cpu(),
        'idf_stats': idf_stats,
        'model': retriever.state_dict(),
        'train_summary': summarize_bank(train),
        'eval_summary': summarize_bank(eval_bank),
    }


def sample_positions(rows: torch.Tensor, *, batch_size: int) -> torch.Tensor:
    return rows[torch.randint(0, rows.numel(), (batch_size,))]


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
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
    retriever, checkpoint_config = load_retriever_for_training(
        args.checkpoint,
        device=device,
        train_doc_sae=args.train_doc_sae,
    )
    if int(train.query_embeddings.shape[1]) != int(checkpoint_config['d_model']):
        raise ValueError('candidate rows do not match checkpoint embedding dim')

    idf, idf_stats = estimate_sae_idf(
        retriever=retriever,
        documents_path=args.train_root / 'documents.jsonl',
        expected_dim=int(checkpoint_config['d_model']),
        n_features=int(checkpoint_config['n_features']),
        active_k=args.doc_active_k,
        batch_size=args.idf_batch_size,
        limit=args.idf_doc_limit,
        device=device,
    )
    idf = idf.to(device)

    trainable_params = [p for p in retriever.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    train_rows = torch.arange(train.kept_rows, dtype=torch.long)
    best_metric = -1.0
    best_event: dict[str, Any] | None = None
    best_path = args.output_dir / 'm310_diff_latent_best.pt'
    latest_path = args.output_dir / 'm310_diff_latent_latest.pt'
    events_path = args.output_dir / 'events.jsonl'

    manifest = {
        'hypothesis': (
            'Backprop through a differentiable latent-BM25 proxy can improve '
            'M310B-style candidate-surface ranking while freezing document atoms.'
        ),
        'expected_win': (
            'M310 fusion-surface MRR/hit improves on M190 validation rows '
            'without needing new posting caches.'
        ),
        'expected_failure_mode': (
            'Candidate-surface IDF, BM25/latent scale mismatch, or row-wise '
            'normalization overfit improves loss but not validation ranking.'
        ),
        'baseline_checkpoint': str(args.checkpoint),
        'changed_objective': (
            'query-side differentiable M310 fusion CE/recall/KL over M190 rows'
        ),
        'assessment_cadence': f'every {args.eval_every} steps',
        'promotion_gate': '+0.002 mrr@10 or +0.005 hit@10 on selected eval surface',
        'kill_condition': 'eval bm25_latent regresses for multiple evals',
        'idf_stats': idf_stats,
        'train_summary': summarize_bank(train),
        'eval_summary': summarize_bank(eval_bank),
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    write_json(args.output_dir / 'run_manifest.json', manifest)

    with events_path.open('w', encoding='utf-8') as event_handle:
        for step in range(0, args.steps + 1):
            if step > 0:
                positions = sample_positions(train_rows, batch_size=args.batch_size)
                progress = step / max(1, args.steps)
                tau = 0.35 + (1.0 - 0.35) * (1.0 - progress)
                mode = 'soft' if step < args.st_after else 'straight_through'
                doc_mode = 'straight_through' if args.train_doc_sae else 'hard'
                query = train.query_embeddings[positions].to(device)
                docs = train.doc_embeddings[positions].to(device)
                labels = train.labels[positions].to(device)
                positive = train.positive_index[positions].to(device)
                dense_scores = train.dense_scores[positions].to(device)
                bm25_scores = train.bm25_scores[positions].to(device)
                out = latent_forward(
                    retriever,
                    query_emb=query,
                    doc_embs=docs,
                    bm25_scores=bm25_scores,
                    idf=idf,
                    query_active_k=args.query_active_k,
                    doc_active_k=args.doc_active_k,
                    latent_query_k3=args.latent_query_k3,
                    bm25_weight=args.bm25_weight,
                    latent_weight=args.latent_weight,
                    feature_mode=mode,
                    doc_feature_mode=doc_mode,
                    retrieval_mode=mode,
                    tau_features=tau,
                    tau_docs=tau,
                    feature_topk_impl=args.feature_topk_impl,
                    retrieval_topk_impl=args.retrieval_topk_impl,
                )
                latent_scores = out['latent_scores']
                fused_scores = out['fused_scores']
                surfaces = fusion_score_surfaces(
                    latent_scores=latent_scores,
                    bm25_scores=bm25_scores,
                    raw_scores=fused_scores,
                    zscore_bm25_weight=args.zscore_bm25_weight,
                    additive_bm25_weight=args.additive_bm25_weight,
                )
                training_scores = select_training_scores(
                    surfaces,
                    mode=args.training_score_mode,
                )
                retrieval_mask = topk_mask(
                    training_scores,
                    retriever.retrieval_k,
                    mode=mode,
                    tau=tau,
                    impl=args.retrieval_topk_impl,
                )
                loss_recall = topk_recall_loss(retrieval_mask, labels)
                loss_single = score_cross_entropy_loss(
                    training_scores,
                    positive,
                    temperature=args.ce_temperature,
                )
                loss_multi = multi_positive_cross_entropy_loss(
                    training_scores,
                    labels,
                    temperature=args.ce_temperature,
                )
                loss_teacher = score_kl_distillation_loss(
                    training_scores,
                    dense_scores,
                    temperature=args.distill_temperature,
                )
                loss_latent_multi = multi_positive_cross_entropy_loss(
                    latent_scores,
                    labels,
                    temperature=args.ce_temperature,
                )
                loss_zscore_multi = multi_positive_cross_entropy_loss(
                    surfaces['zscore'],
                    labels,
                    temperature=args.ce_temperature,
                )
                loss_additive_multi = multi_positive_cross_entropy_loss(
                    surfaces['additive_minmax'],
                    labels,
                    temperature=args.ce_temperature,
                )
                loss_zscore_teacher = score_kl_distillation_loss(
                    surfaces['zscore'],
                    dense_scores,
                    temperature=args.distill_temperature,
                )
                loss_additive_teacher = score_kl_distillation_loss(
                    surfaces['additive_minmax'],
                    dense_scores,
                    temperature=args.distill_temperature,
                )
                loss = (
                    args.loss_recall * loss_recall
                    + args.loss_single_ce * loss_single
                    + args.loss_multi_ce * loss_multi
                    + args.loss_teacher_kl * loss_teacher
                    + args.loss_latent_multi_ce * loss_latent_multi
                    + args.loss_zscore_multi_ce * loss_zscore_multi
                    + args.loss_additive_multi_ce * loss_additive_multi
                    + args.loss_zscore_teacher_kl * loss_zscore_teacher
                    + args.loss_additive_teacher_kl * loss_additive_teacher
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
            else:
                tau = 1.0
                mode = 'hard'
                loss = torch.tensor(0.0)
                loss_recall = loss_single = loss_multi = loss_teacher = loss_latent_multi = loss
                loss_zscore_multi = loss_additive_multi = loss
                loss_zscore_teacher = loss_additive_teacher = loss
                out = {
                    'query_mass': torch.tensor(0.0),
                    'doc_mass': torch.tensor(0.0),
                }

            should_eval = (
                step == 0
                or step == args.steps
                or (step > 0 and args.eval_every > 0 and step % args.eval_every == 0)
            )
            if not should_eval:
                continue
            eval_groups = evaluate_all_groups(
                retriever,
                eval_bank,
                batch_size=args.eval_batch_size,
                device=device,
                idf=idf,
                args=args,
            )
            train_groups = evaluate_all_groups(
                retriever,
                train,
                batch_size=args.eval_batch_size,
                device=device,
                idf=idf,
                args=args,
            )
            metric = selection_metric_for_args(eval_groups, args)
            event = {
                'elapsed_seconds': time.perf_counter() - started,
                'event': 'eval',
                'step': step,
                'mode': mode,
                'tau': float(tau),
                'loss': float(loss.detach().cpu()),
                'loss_recall': float(loss_recall.detach().cpu()),
                'loss_single_ce': float(loss_single.detach().cpu()),
                'loss_multi_ce': float(loss_multi.detach().cpu()),
                'loss_teacher_kl': float(loss_teacher.detach().cpu()),
                'loss_latent_multi_ce': float(loss_latent_multi.detach().cpu()),
                'loss_zscore_multi_ce': float(loss_zscore_multi.detach().cpu()),
                'loss_additive_multi_ce': float(loss_additive_multi.detach().cpu()),
                'loss_zscore_teacher_kl': float(loss_zscore_teacher.detach().cpu()),
                'loss_additive_teacher_kl': float(loss_additive_teacher.detach().cpu()),
                'query_mass': float(out['query_mass'].detach().float().mean().cpu()),
                'doc_mass': float(out['doc_mass'].detach().float().mean().cpu()),
                'selection_metric': float(metric),
                'eval': eval_groups,
                'train': {'all': train_groups['all']},
            }
            event_handle.write(json.dumps(event, sort_keys=True) + '\n')
            event_handle.flush()
            print(json.dumps(event, sort_keys=True), flush=True)
            payload = checkpoint_payload(
                args=args,
                retriever=retriever,
                event=event,
                idf=idf,
                idf_stats=idf_stats,
                train=train,
                eval_bank=eval_bank,
            )
            torch.save(payload, latest_path)
            if args.save_every_eval:
                torch.save(payload, args.output_dir / f'm310_diff_latent_step{step}.pt')
            if metric > best_metric:
                best_metric = float(metric)
                best_event = event
                torch.save(payload, best_path)

    summary = {
        'best_event': best_event,
        'best_metric': best_metric,
        'best_path': str(best_path),
        'elapsed_seconds': time.perf_counter() - started,
        'latest_path': str(latest_path),
        'run_name': args.output_dir.name,
    }
    write_json(args.output_dir / 'm310_diff_latent_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
