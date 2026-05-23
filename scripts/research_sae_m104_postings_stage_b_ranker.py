#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import time
import zlib
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from research_sae_block_max_sim import doc_impacts, latent_df
from research_sae_candidate_budget_rerank import (
    build_doc_indices_by_dim,
    build_postings_by_dim,
)
from research_sae_common import load_latent_records, write_json
from research_sae_m99_stage_b_candidate_residual import (
    ResidualRow,
    raw_candidate_features,
)
from research_sae_m101_batched_stage_b_ranker import (
    BatchedCandidateResidualRanker,
    batched_pairwise_rank_loss,
    fixed_scores,
    masked_log_softmax,
    padded_batch,
)
from research_sae_m103_postings_runtime_candidate_path import (
    DEFAULT_CORPUS_ROOT,
    DEFAULT_EXPORT_JSON,
    QueryContext,
    RunConfig,
    RuntimeCandidateRow,
    build_bm25_postings_for_mode,
    build_query_contexts,
    build_rankings,
    generate_runtime_rows,
    load_qrels,
    load_text_records,
    parse_int_csv,
    summarize_quality,
    trace_summary,
)


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/m104-postings-stage-b-ranker-v0',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M104 retrains the Stage-B residual ranker on postings-generated '
            'candidate rows instead of the old M98 candidate surface.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--latent-run', default='m96_k512')
    parser.add_argument('--m101-export-json', type=Path, default=DEFAULT_EXPORT_JSON)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', default='plain')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--active-dims', type=int, default=8)
    parser.add_argument('--postings-per-dim', type=int, default=16)
    parser.add_argument('--bm25-candidate-k', type=int, default=100)
    parser.add_argument('--sae-query-max-df-ratio', type=float, default=1.0)
    parser.add_argument('--epochs', type=int, default=260)
    parser.add_argument('--learning-rate', type=float, default=0.006)
    parser.add_argument('--hidden-dim', type=int, default=48)
    parser.add_argument('--residual-max', type=float, default=0.20)
    parser.add_argument('--teacher-weight', type=float, default=0.55)
    parser.add_argument('--qrel-weight', type=float, default=0.85)
    parser.add_argument('--pairwise-weight', type=float, default=0.45)
    parser.add_argument('--regularization-weight', type=float, default=0.025)
    parser.add_argument('--fixed-sae-weight', type=float, default=2.0)
    parser.add_argument('--teacher-temperature', type=float, default=0.75)
    parser.add_argument('--pairwise-negatives', type=int, default=48)
    parser.add_argument('--seed', type=int, default=104)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def choose_device(value: str) -> torch.device:
    if value != 'auto':
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def stable_split_rows(
    rows: Sequence[RuntimeCandidateRow],
) -> list[RuntimeCandidateRow]:
    by_family: dict[str, list[RuntimeCandidateRow]] = defaultdict(list)
    for row in rows:
        by_family[row.family].append(row)
    output = []
    for family_rows in by_family.values():
        ordered = sorted(
            family_rows,
            key=lambda row: (
                zlib.crc32(row.query_id.encode('utf-8')),
                row.query_id,
            ),
        )
        count = len(ordered)
        if count == 1:
            split_names = ['train']
        elif count == 2:
            split_names = ['train', 'holdout']
        else:
            train_cut = max(1, int(count * 0.70))
            validation_cut = max(train_cut + 1, int(count * 0.85))
            validation_cut = min(validation_cut, count - 1)
            split_names = []
            for index in range(count):
                if index < train_cut:
                    split_names.append('train')
                elif index < validation_cut:
                    split_names.append('validation')
                else:
                    split_names.append('holdout')
        for row, split in zip(ordered, split_names):
            output.append(with_split(row, split))
    return sorted(output, key=lambda row: row.query_id)


def with_split(row: RuntimeCandidateRow, split: str) -> RuntimeCandidateRow:
    return replace(
        row,
        split=split,
        row=replace(row.row, split=split),
    )


def split_rows(
    rows: Sequence[RuntimeCandidateRow],
    split: str,
) -> list[RuntimeCandidateRow]:
    if split == 'eval':
        return [row for row in rows if row.split != 'train']
    if split == 'all':
        return list(rows)
    return [row for row in rows if row.split == split]


def renormalize_query_features(
    rows: Sequence[RuntimeCandidateRow],
    old_feature_meta: dict[str, Any],
) -> tuple[list[RuntimeCandidateRow], dict[str, Any]]:
    old_mean = torch.tensor(old_feature_meta['feature_mean'], dtype=torch.float32)
    old_std = torch.tensor(old_feature_meta['feature_std'], dtype=torch.float32)
    raw_features = [
        row.row.features.float() * old_std + old_mean
        for row in rows
    ]
    train_indices = [
        index for index, row in enumerate(rows) if row.split == 'train'
    ]
    train_raw = torch.stack([raw_features[index] for index in train_indices])
    mean = torch.mean(train_raw, dim=0)
    std = torch.std(train_raw, dim=0, unbiased=False).clamp_min(1.0e-6)
    output = []
    for row, raw in zip(rows, raw_features):
        base = replace(row.row, features=(raw - mean) / std)
        output.append(replace(row, row=base))
    return output, {
        'tau': old_feature_meta['tau'],
        'feature_mean': mean.tolist(),
        'feature_std': std.tolist(),
    }


def build_residual_rows_with_train_meta(
    rows: Sequence[RuntimeCandidateRow],
) -> tuple[list[ResidualRow], dict[str, Any]]:
    raw = [raw_candidate_features(row.row) for row in rows]
    train_indices = [
        index for index, row in enumerate(rows) if row.split == 'train'
    ]
    train_features = torch.cat([raw[index] for index in train_indices], dim=0)
    mean = torch.mean(train_features, dim=0)
    std = torch.std(train_features, dim=0, unbiased=False).clamp_min(1.0e-6)
    residual_rows = [
        ResidualRow(
            base=row.row,
            candidate_features=(features - mean) / std,
        )
        for row, features in zip(rows, raw)
    ]
    return residual_rows, {
        'candidate_feature_mean': mean.tolist(),
        'candidate_feature_std': std.tolist(),
        'candidate_feature_dim': int(mean.numel()),
    }


def split_indices(batch, split: str) -> torch.Tensor:
    if split == 'eval':
        values = [i for i, value in enumerate(batch.splits) if value != 'train']
    else:
        values = [i for i, value in enumerate(batch.splits) if value == split]
    return torch.tensor(values, dtype=torch.long)


def qrel_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    positives = (labels > 0.0) & mask
    target = labels.clamp_min(0.0) * mask.float()
    sums = target.sum(dim=1, keepdim=True)
    log_probs = masked_log_softmax(scores, mask)
    per_row = -(target / sums.clamp_min(1.0e-12) * log_probs).sum(dim=1)
    return torch.where(
        positives.any(dim=1),
        per_row,
        torch.zeros_like(per_row),
    )


def fixed_teacher_targets(
    bm25: torch.Tensor,
    sae: torch.Tensor,
    mask: torch.Tensor,
    *,
    fixed_sae_weight: float,
    temperature: float,
) -> torch.Tensor:
    teacher = (bm25 + fixed_sae_weight * sae) / max(temperature, 1.0e-6)
    return torch.softmax(teacher.masked_fill(~mask, -1.0e9), dim=1)


def train_loss(
    model: BatchedCandidateResidualRanker,
    batch,
    indices: torch.Tensor,
    *,
    qrel_weight: float,
    teacher_weight: float,
    pairwise_weight: float,
    regularization_weight: float,
    fixed_sae_weight: float,
    teacher_temperature: float,
    pairwise_negatives: int,
) -> torch.Tensor:
    scores = model(batch, indices)
    labels = batch.labels[indices]
    bm25 = batch.bm25[indices]
    sae = batch.sae[indices]
    mask = batch.mask[indices]
    log_probs = masked_log_softmax(scores, mask)
    qloss = qrel_loss(scores, labels, mask)
    target = fixed_teacher_targets(
        bm25,
        sae,
        mask,
        fixed_sae_weight=fixed_sae_weight,
        temperature=teacher_temperature,
    )
    tloss = (
        target
        * (torch.log(target.clamp_min(1.0e-12)) - log_probs)
    ).sum(dim=1)
    fixed_teacher = bm25 + fixed_sae_weight * sae
    ploss = batched_pairwise_rank_loss(
        scores,
        labels,
        fixed_teacher,
        mask,
        max_negatives=pairwise_negatives,
    )
    reg = ((scores - fixed_teacher).square() * mask.float()).sum(dim=1)
    reg = reg / mask.float().sum(dim=1).clamp_min(1.0)
    loss = qrel_weight * qloss + teacher_weight * tloss
    loss = loss + pairwise_weight * ploss + regularization_weight * reg
    return loss.mean()


def fixed_score_tensor(batch, indices: torch.Tensor, fixed_sae_weight: float) -> torch.Tensor:
    if fixed_sae_weight == 2.0:
        return fixed_scores(batch, indices, 'bm25_sae_w2')
    return batch.bm25[indices] + fixed_sae_weight * batch.sae[indices]


def inverse_softplus(value: float) -> float:
    return float(torch.log(torch.expm1(torch.tensor(value))).item())


def initialize_from_fixed_scorer(
    model: BatchedCandidateResidualRanker,
    *,
    fixed_sae_weight: float,
) -> None:
    # M104 is a residual repair over fixed BM25+SAE. Starting from random
    # scales makes the model relearn a worse scorer before it can improve it.
    with torch.no_grad():
        for parameter in model.scale_head.parameters():
            parameter.zero_()
        model.scale_head[-1].bias.fill_(inverse_softplus(fixed_sae_weight))
        model.cross_logit.fill_(-8.0)
        model.residual_logit.fill_(-8.0)


def quality_for_scores(
    runtime_rows: Sequence[RuntimeCandidateRow],
    scores_by_row: Sequence[torch.Tensor],
    qrels: dict[str, dict[str, float]],
    *,
    split: str,
    top_k: int,
) -> dict[str, float]:
    rows = split_rows(runtime_rows, split)
    row_indices = [runtime_rows.index(row) for row in rows]
    rankings = build_rankings(
        rows=rows,
        scores_by_row=[scores_by_row[index] for index in row_indices],
        top_k=top_k,
    )
    query_ids = [row.query_id for row in rows if row.query_id in qrels]
    return summarize_quality(rankings=rankings, query_ids=query_ids, qrels=qrels)


def tensor_scores_to_rows(
    runtime_rows: Sequence[RuntimeCandidateRow],
    tensor: torch.Tensor,
) -> list[torch.Tensor]:
    return [
        tensor[index, : runtime_rows[index].row.labels.numel()].detach().cpu()
        for index in range(len(runtime_rows))
    ]


def evaluate_model(
    runtime_rows: Sequence[RuntimeCandidateRow],
    batch,
    model: BatchedCandidateResidualRanker,
    qrels: dict[str, dict[str, float]],
    *,
    fixed_sae_weight: float,
    top_k: int,
) -> dict[str, Any]:
    indices = torch.arange(len(runtime_rows), dtype=torch.long, device=batch.labels.device)
    model.eval()
    with torch.no_grad():
        model_tensor = model(batch, indices).detach().cpu()
        fixed_tensor = fixed_score_tensor(
            batch,
            indices,
            fixed_sae_weight,
        ).detach().cpu()
    model_scores = tensor_scores_to_rows(runtime_rows, model_tensor)
    fixed_scores_by_row = tensor_scores_to_rows(runtime_rows, fixed_tensor)
    output: dict[str, Any] = {}
    for split in ['train', 'validation', 'holdout', 'eval', 'all']:
        output[split] = {
            'm104_postings_ranker': quality_for_scores(
                runtime_rows,
                model_scores,
                qrels,
                split=split,
                top_k=top_k,
            ),
            'fixed_bm25_sae': quality_for_scores(
                runtime_rows,
                fixed_scores_by_row,
                qrels,
                split=split,
                top_k=top_k,
            ),
        }
    return output


def selection_score(result: dict[str, float], baseline: dict[str, float]) -> float:
    base = (
        result['ndcg@10']
        + 0.5 * result['mrr@20']
        + 0.25 * result['recall@100']
        + 0.25 * result['map@100']
    )
    ndcg_gap = max(0.0, baseline['ndcg@10'] - result['ndcg@10'])
    map_gap = max(0.0, baseline['map@100'] - result['map@100'])
    return base - 0.75 * ndcg_gap - 0.50 * map_gap


def export_payload(
    args: argparse.Namespace,
    model: BatchedCandidateResidualRanker,
    feature_meta: dict[str, Any],
    candidate_feature_meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'kind': 'm104_postings_stage_b_ranker',
        'model': {
            'hidden_dim': args.hidden_dim,
            'residual_max': args.residual_max,
            'state_dict': {
                key: value.detach().cpu().tolist()
                for key, value in model.state_dict().items()
            },
        },
        'feature_meta': feature_meta,
        'candidate_feature_meta': candidate_feature_meta,
        'candidate_config': {
            'active_dims': args.active_dims,
            'postings_per_dim': args.postings_per_dim,
            'bm25_candidate_k': args.bm25_candidate_k,
        },
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M104 Postings Stage-B Ranker Report',
        '',
        'M104 retrains the Stage-B residual ranker on M103 postings-generated ',
        'candidate rows. This directly tests whether M103 broke M101 because ',
        'of candidate-distribution shift.',
        '',
        '## Data',
        '',
    ]
    for key, value in payload['data'].items():
        lines.append(f'- `{key}`: `{value}`')
    lines.extend([
        '',
        '## Split Metrics',
        '',
        '| Split | Run | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for split in ['validation', 'holdout', 'eval', 'all']:
        for run in ['fixed_bm25_sae', 'm104_postings_ranker']:
            row = payload['metrics'][split][run]
            lines.append(
                f"| `{split}` | `{run}` | {row['recall@100']:.4f} | "
                f"{row['mrr@20']:.4f} | {row['ndcg@10']:.4f} | "
                f"{row['map@100']:.4f} |"
            )
    lines.extend([
        '',
        '## Training',
        '',
        f"- `best_epoch`: `{payload['training']['best_epoch']}`",
        f"- `best_validation_score`: "
        f"`{payload['training']['best_validation_score']:.6f}`",
        f"- `elapsed_seconds`: `{payload['training']['elapsed_seconds']:.2f}`",
        f"- `device`: `{payload['config']['device']}`",
        '',
        '## Decision',
        '',
    ])
    holdout = payload['metrics']['holdout']
    fixed = holdout['fixed_bm25_sae']
    model = holdout['m104_postings_ranker']
    delta_ndcg = model['ndcg@10'] - fixed['ndcg@10']
    delta_map = model['map@100'] - fixed['map@100']
    if delta_ndcg > 0.0 and delta_map > 0.0:
        decision = [
            '- M104 passes the first postings-distribution repair check: ',
            '  holdout NDCG and MAP both improve over fixed scoring.',
            '- The gain is modest, so the next step should broaden candidate ',
            '  configs or add candidate-cost-aware training before SQL work.',
        ]
    else:
        decision = [
            '- M104 does not beat fixed scoring on holdout.',
            '- The next step is candidate-generation-aware objective redesign ',
            '  rather than direct PostgreSQL integration.',
        ]
    lines.extend([
        f"- Holdout NDCG delta vs fixed: `{delta_ndcg:+.4f}`.",
        f"- Holdout MAP delta vs fixed: `{delta_map:+.4f}`.",
    ])
    lines.extend(decision)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def load_data(args: argparse.Namespace, m101_export: dict[str, Any]) -> tuple[
    list[RuntimeCandidateRow],
    dict[str, dict[str, float]],
    dict[str, Any],
]:
    documents = load_text_records(args.corpus_root / 'documents.jsonl')
    queries = load_text_records(args.corpus_root / 'queries.jsonl')
    if args.max_queries > 0:
        queries = queries[: args.max_queries]
    qrels = load_qrels(args.corpus_root / 'quality_qrels.json')
    latent_root = args.corpus_root / args.latent_run
    doc_latents = load_latent_records(latent_root / 'doc_latents.jsonl')
    query_latents = load_latent_records(latent_root / 'query_latents.jsonl')
    if args.max_queries > 0:
        allowed = {query.record_id for query in queries}
        query_latents = [
            latent for latent in query_latents if latent.record_id in allowed
        ]
    impacts = doc_impacts(doc_latents, score_mode=args.score_mode)
    df = latent_df(doc_latents)
    postings_by_dim = build_postings_by_dim(
        impacts=impacts,
        documents=documents,
    )
    doc_indices_by_dim = build_doc_indices_by_dim(
        postings_by_dim=postings_by_dim,
        postings_per_dim=args.postings_per_dim,
    )
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    max_df = max(1, int(len(documents) * args.sae_query_max_df_ratio))
    contexts = build_query_contexts(
        queries=queries,
        query_latents_by_id={latent.record_id: latent for latent in query_latents},
        bm25_postings=bm25_postings,
        bm25_mode=args.bm25_mode,
        df=df,
        max_df=max_df,
    )
    config = RunConfig(
        active_dims=args.active_dims,
        postings_per_dim=args.postings_per_dim,
        bm25_candidate_k=args.bm25_candidate_k,
    )
    runtime_rows = generate_runtime_rows(
        config=config,
        documents=documents,
        contexts=contexts,
        qrels=qrels,
        impacts=impacts,
        df=df,
        doc_indices_by_dim=doc_indices_by_dim,
        feature_meta=m101_export['feature_meta'],
        top_k=args.top_k,
    )
    split = stable_split_rows(runtime_rows)
    renormalized, feature_meta = renormalize_query_features(
        split,
        m101_export['feature_meta'],
    )
    data = {
        'documents': len(documents),
        'queries': len(queries),
        'runtime_rows': len(renormalized),
        'train_rows': len(split_rows(renormalized, 'train')),
        'validation_rows': len(split_rows(renormalized, 'validation')),
        'holdout_rows': len(split_rows(renormalized, 'holdout')),
        'bm25_terms': bm25_stats['dimensions'],
        'bm25_postings': bm25_stats['postings'],
        'sae_dims': len(postings_by_dim),
        'sae_postings': sum(len(rows) for rows in postings_by_dim.values()),
        **trace_summary([row.trace for row in renormalized]),
    }
    return renormalized, qrels, {'data': data, 'feature_meta': feature_meta}


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    device = choose_device(args.device)
    m101_export = json.loads(args.m101_export_json.read_text(encoding='utf-8'))
    runtime_rows, qrels, meta = load_data(args, m101_export)
    residual_rows, candidate_meta = build_residual_rows_with_train_meta(
        runtime_rows,
    )
    batch = padded_batch(residual_rows).to(device)
    train_indices = split_indices(batch, 'train').to(device)
    validation_indices = split_indices(batch, 'validation').to(device)
    model = BatchedCandidateResidualRanker(
        query_feature_dim=batch.query_features.shape[1],
        candidate_feature_dim=batch.candidate_features.shape[2],
        hidden_dim=args.hidden_dim,
        residual_max=args.residual_max,
    ).to(device)
    initialize_from_fixed_scorer(model, fixed_sae_weight=args.fixed_sae_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_score = float('-inf')
    history = []
    initial_metrics = evaluate_model(
        runtime_rows,
        batch,
        model,
        qrels,
        fixed_sae_weight=args.fixed_sae_weight,
        top_k=args.top_k,
    )
    best_score = selection_score(
        initial_metrics['validation']['m104_postings_ranker'],
        initial_metrics['validation']['fixed_bm25_sae'],
    )
    best_epoch = 0
    best_state = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }
    history.append({
        'epoch': 0,
        'loss': None,
        'validation_score': best_score,
        'validation': initial_metrics['validation'],
    })
    print(
        f'epoch=0 loss=nan val_score={best_score:.6f} '
        f"val_ndcg={initial_metrics['validation']['m104_postings_ranker']['ndcg@10']:.4f}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = train_loss(
            model,
            batch,
            train_indices,
            qrel_weight=args.qrel_weight,
            teacher_weight=args.teacher_weight,
            pairwise_weight=args.pairwise_weight,
            regularization_weight=args.regularization_weight,
            fixed_sae_weight=args.fixed_sae_weight,
            teacher_temperature=args.teacher_temperature,
            pairwise_negatives=args.pairwise_negatives,
        )
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            metrics = evaluate_model(
                runtime_rows,
                batch,
                model,
                qrels,
                fixed_sae_weight=args.fixed_sae_weight,
                top_k=args.top_k,
            )
            score = selection_score(
                metrics['validation']['m104_postings_ranker'],
                metrics['validation']['fixed_bm25_sae'],
            )
            history.append({
                'epoch': epoch,
                'loss': float(loss.item()),
                'validation_score': score,
                'validation': metrics['validation'],
            })
            print(
                f'epoch={epoch} loss={loss.item():.6f} '
                f'val_score={score:.6f} '
                f"val_ndcg={metrics['validation']['m104_postings_ranker']['ndcg@10']:.4f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = evaluate_model(
        runtime_rows,
        batch,
        model,
        qrels,
        fixed_sae_weight=args.fixed_sae_weight,
        top_k=args.top_k,
    )
    output = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'corpus_root': str(args.corpus_root),
            'latent_run': args.latent_run,
            'm101_export_json': str(args.m101_export_json),
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'top_k': args.top_k,
            'candidate_config': {
                'active_dims': args.active_dims,
                'postings_per_dim': args.postings_per_dim,
                'bm25_candidate_k': args.bm25_candidate_k,
            },
            'epochs': args.epochs,
            'learning_rate': args.learning_rate,
            'hidden_dim': args.hidden_dim,
            'residual_max': args.residual_max,
            'teacher_weight': args.teacher_weight,
            'qrel_weight': args.qrel_weight,
            'pairwise_weight': args.pairwise_weight,
            'regularization_weight': args.regularization_weight,
            'fixed_sae_weight': args.fixed_sae_weight,
            'teacher_temperature': args.teacher_temperature,
            'seed': args.seed,
            'device': str(device),
        },
        'data': meta['data'],
        'feature_meta': meta['feature_meta'],
        'candidate_feature_meta': candidate_meta,
        'training': {
            'best_epoch': best_epoch,
            'best_validation_score': best_score,
            'elapsed_seconds': time.perf_counter() - started,
            'history': history,
        },
        'metrics': metrics,
        'export': export_payload(
            args,
            model,
            meta['feature_meta'],
            candidate_meta,
        ),
    }
    write_json(args.output_dir / 'm104_postings_stage_b_ranker.json', output)
    write_json(args.output_dir / 'm104_postings_stage_b_ranker_export.json', output['export'])
    render_markdown(output, args.output_dir / 'summary.md')
    print(f'wrote M104 postings Stage-B ranker -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
