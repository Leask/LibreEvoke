#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    ensure_dir,
    qrels_from_queries,
    write_json,
    write_latent_records,
)
from research_sae_m29_query_ranking_train import (
    DEFAULT_DATASETS,
    DEFAULT_DATA_ROOT,
    DEFAULT_PREFIX_CACHE,
    DatasetContext,
    build_context,
    build_examples,
    candidate_matrix,
    current_student_rankings,
    format_weight,
    freeze_for_query_training,
    latent_df_cost,
    parse_float_csv,
    target_vector,
    token_ids,
    trace_candidate_counts,
)
from research_sae_m30_query_calibration_train import (
    METRIC_KEYS,
    bm25_concentration,
    metric_row,
    source_collapses,
)
from research_sae_text_atom_eval_checkpoint import load_checkpoint
from research_sae_text_atom_train import (
    TextAtomCollator,
    TextAtomDataset,
    TextAtomEncoder,
    TextAtomExample,
)
from research_sae_unified_sparse_eval import Rankings, scan_query


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    REPO_ROOT / 'results/sae/m29/query-ranking-arm-a/query_ranking_text_atom_student.pt'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m31/joint-final-ranking'


@dataclass(frozen=True)
class QueryJointOutputs:
    latents: list[LatentRecord]
    bm25_scales: dict[str, float]
    sae_scales: dict[str, float]
    residuals: dict[str, float]


class JointWeightHead(nn.Module):
    def __init__(self, *, hidden_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(features)
        bm25_scale = 0.50 + 1.25 * torch.sigmoid(raw[:, 0])
        sae_scale = 0.05 + 1.45 * torch.sigmoid(raw[:, 1])
        residual = torch.sigmoid(raw[:, 2])
        return bm25_scale, sae_scale, residual


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M31 joint final-ranking query-side trainer.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        '--train-data-root',
        type=Path,
        default=None,
        help=(
            'Optional training artifact root. Defaults to --data-root for '
            'backward-compatible M31 runs.'
        ),
    )
    parser.add_argument(
        '--eval-data-root',
        type=Path,
        default=None,
        help=(
            'Optional evaluation artifact root. Use this with M32 clean splits '
            'to keep train and held-out evaluation surfaces separate.'
        ),
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--train-datasets', nargs='+', default=None)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--prefix-cache-root', type=Path, default=DEFAULT_PREFIX_CACHE)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--base-bm25-scale', type=float, default=1.0)
    parser.add_argument('--base-sae-scale', type=float, default=0.75)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--student-sae-weight', type=float, default=0.75)
    parser.add_argument('--student-sae-weight-grid', default='0.25,0.5,0.75,1.0')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-candidates', type=int, default=220)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--head-learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--teacher-temperature', type=float, default=0.15)
    parser.add_argument('--student-temperature', type=float, default=0.15)
    parser.add_argument('--qrel-margin', type=float, default=0.25)
    parser.add_argument('--teacher-near-tie-margin', type=float, default=0.10)
    parser.add_argument('--bm25-preserve-margin', type=float, default=0.20)
    parser.add_argument('--bm25-preserve-threshold', type=float, default=0.25)
    parser.add_argument('--teacher-loss-weight', type=float, default=1.0)
    parser.add_argument('--qrel-loss-weight', type=float, default=0.20)
    parser.add_argument('--bm25-preserve-weight', type=float, default=0.70)
    parser.add_argument('--fanout-loss-weight', type=float, default=0.02)
    parser.add_argument('--support-aux-weight', type=float, default=0.02)
    parser.add_argument('--value-aux-weight', type=float, default=0.05)
    parser.add_argument('--scale-prior-weight', type=float, default=0.02)
    parser.add_argument('--freeze-query-encoder', action='store_true')
    parser.add_argument('--collapse-aware-selection', action='store_true')
    parser.add_argument('--train-query-limit', type=int, default=0)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--seed', type=int, default=43)
    return parser.parse_args()


def static_features(
    *,
    query_text: str,
    bm25_scores: Sequence[float],
) -> tuple[float, float]:
    query_len = min(1.0, len(query_text.split()) / 64.0)
    return query_len, bm25_concentration(bm25_scores)


def joint_features(
    *,
    query_soft: torch.Tensor,
    query_len: float,
    bm25_conc: float,
    df_cost: torch.Tensor,
) -> torch.Tensor:
    row = query_soft.squeeze(0).clamp_min(0.0)
    mass = row.sum().clamp_min(1.0e-6)
    probs = row / mass
    entropy = -torch.sum(probs * torch.log(probs.clamp_min(1.0e-8)))
    entropy = entropy / math.log(max(2, row.numel()))
    top_mass = torch.max(probs)
    fanout = torch.sum(probs * df_cost)
    return torch.stack(
        [
            torch.tensor(query_len, dtype=torch.float32, device=row.device),
            torch.tensor(bm25_conc, dtype=torch.float32, device=row.device),
            entropy,
            top_mass,
            fanout,
        ],
    ).unsqueeze(0)


def train_model(
    *,
    model: TextAtomEncoder,
    head: JointWeightHead,
    vocab: dict[str, int],
    contexts: dict[str, DatasetContext],
    examples: list[Any],
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = torch.device(args.device)
    latent_dims = int(checkpoint_config['latent_dims'])
    max_tokens = int(checkpoint_config['max_tokens'])
    feature_mode = str(checkpoint_config['feature_mode'])
    if args.freeze_query_encoder:
        for parameter in model.parameters():
            parameter.requires_grad = False
    else:
        freeze_for_query_training(model)
    model_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {'params': model_params, 'lr': args.learning_rate},
            {'params': list(head.parameters()), 'lr': args.head_learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    bce = nn.BCEWithLogitsLoss()
    df_cost_by_dataset = {
        name: latent_df_cost(context.doc_latents, latent_dims=latent_dims).to(device)
        for name, context in contexts.items()
    }
    rng = random.Random(args.seed)
    epoch_rows: list[dict[str, float]] = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        totals: dict[str, list[float]] = {
            'loss': [],
            'teacher': [],
            'qrel': [],
            'bm25_preserve': [],
            'fanout': [],
        }
        for example in examples:
            optimizer.zero_grad(set_to_none=True)
            context = contexts[example.dataset]
            ids = token_ids(
                text=example.query_text,
                vocab=vocab,
                max_tokens=max_tokens,
                feature_mode=feature_mode,
            ).to(device)
            kinds = torch.ones((1,), dtype=torch.long, device=device)
            support_logits, values = model(ids, kinds)
            query_soft = torch.sigmoid(support_logits) * values
            docs = candidate_matrix(
                example=example,
                context=context,
                latent_dims=latent_dims,
                device=device,
            )
            sae_scores = torch.matmul(docs, query_soft.squeeze(0))
            bm25_scores = torch.tensor(
                example.bm25_scores,
                dtype=torch.float32,
                device=device,
            )
            query_len, bm25_conc = static_features(
                query_text=example.query_text,
                bm25_scores=example.bm25_scores,
            )
            features = joint_features(
                query_soft=query_soft,
                query_len=query_len,
                bm25_conc=bm25_conc,
                df_cost=df_cost_by_dataset[example.dataset],
            )
            bm25_scale, sae_scale, residual_gate = head(features)
            student_scores = bm25_scale[0] * bm25_scores + sae_scale[0] * sae_scores
            teacher_scores = torch.tensor(
                example.teacher_scores,
                dtype=torch.float32,
                device=device,
            )
            target = torch.softmax(
                teacher_scores / max(args.teacher_temperature, 1.0e-6),
                dim=0,
            )
            log_probs = torch.log_softmax(
                student_scores / max(args.student_temperature, 1.0e-6),
                dim=0,
            )
            teacher_loss = -torch.sum(target * log_probs)
            qrel_mask = torch.tensor(
                example.qrel_mask,
                dtype=torch.bool,
                device=device,
            )
            qrel_gains = torch.tensor(
                example.qrel_gains,
                dtype=torch.float32,
                device=device,
            )
            if torch.any(qrel_mask) and torch.any(~qrel_mask):
                pos = student_scores[qrel_mask].view(-1, 1)
                neg = student_scores[~qrel_mask].view(1, -1)
                teacher_pos = teacher_scores[qrel_mask].view(-1, 1)
                teacher_neg = teacher_scores[~qrel_mask].view(1, -1)
                near_tie = (
                    teacher_neg - teacher_pos
                ) <= args.teacher_near_tie_margin
                pairwise = torch.nn.functional.softplus(
                    args.qrel_margin - (pos - neg)
                )
                gains = qrel_gains[qrel_mask].view(-1, 1).clamp_min(1.0e-3)
                qrel_loss = (
                    residual_gate[0]
                    * torch.sum(pairwise * near_tie.float() * gains)
                    / torch.sum(near_tie.float() * gains).clamp_min(1.0)
                )
                guard_pos = qrel_mask & (bm25_scores >= args.bm25_preserve_threshold)
                if torch.any(guard_pos):
                    gpos = student_scores[guard_pos].view(-1, 1)
                    gneg = student_scores[~qrel_mask].view(1, -1)
                    gbm25 = bm25_scores[guard_pos].view(-1, 1).clamp_min(1.0e-3)
                    preserve = torch.nn.functional.softplus(
                        args.bm25_preserve_margin - (gpos - gneg)
                    )
                    bm25_preserve_loss = torch.sum(preserve * gbm25) / gbm25.sum()
                else:
                    bm25_preserve_loss = torch.zeros(
                        (),
                        dtype=torch.float32,
                        device=device,
                    )
            else:
                qrel_loss = torch.zeros((), dtype=torch.float32, device=device)
                bm25_preserve_loss = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=device,
                )
            mass = torch.sum(query_soft).clamp_min(1.0e-6)
            fanout_loss = (
                torch.sum(query_soft.squeeze(0) * df_cost_by_dataset[example.dataset])
                / mass
            )
            support_target, value_target = target_vector(
                dims=example.teacher_dims,
                weights=example.teacher_weights,
                latent_dims=latent_dims,
                device=device,
            )
            support_loss = bce(support_logits, support_target)
            if example.teacher_dims:
                index = torch.tensor(
                    example.teacher_dims,
                    dtype=torch.long,
                    device=device,
                ).unsqueeze(0)
                value_loss = torch.mean(
                    (
                        torch.gather(values, dim=1, index=index)
                        - torch.gather(value_target, dim=1, index=index)
                    ) ** 2
                )
            else:
                value_loss = torch.zeros((), dtype=torch.float32, device=device)
            scale_prior = (
                (bm25_scale[0] - args.base_bm25_scale) ** 2
                + (sae_scale[0] - args.base_sae_scale) ** 2
            )
            loss = (
                args.teacher_loss_weight * teacher_loss
                + args.qrel_loss_weight * qrel_loss
                + args.bm25_preserve_weight * bm25_preserve_loss
                + args.fanout_loss_weight * fanout_loss
                + args.support_aux_weight * support_loss
                + args.value_aux_weight * value_loss
                + args.scale_prior_weight * scale_prior
            )
            loss.backward()
            params = model_params + list(head.parameters())
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            totals['loss'].append(float(loss.detach().cpu()))
            totals['teacher'].append(float(teacher_loss.detach().cpu()))
            totals['qrel'].append(float(qrel_loss.detach().cpu()))
            totals['bm25_preserve'].append(float(bm25_preserve_loss.detach().cpu()))
            totals['fanout'].append(float(fanout_loss.detach().cpu()))
        row = {
            'epoch': float(epoch + 1),
            **{key: statistics.fmean(values) for key, values in totals.items()},
        }
        epoch_rows.append(row)
        print(
            f'epoch {epoch + 1}/{args.epochs} loss={row["loss"]:.6f} '
            f'teacher={row["teacher"]:.6f} qrel={row["qrel"]:.6f} '
            f'bm25_preserve={row["bm25_preserve"]:.6f} '
            f'fanout={row["fanout"]:.6f}',
            flush=True,
        )
    return {
        'elapsed_seconds': time.perf_counter() - started,
        'examples': len(examples),
        'epochs': epoch_rows,
        'final_loss': epoch_rows[-1]['loss'] if epoch_rows else None,
    }


def encode_outputs(
    *,
    model: TextAtomEncoder,
    head: JointWeightHead,
    vocab: dict[str, int],
    context: DatasetContext,
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> QueryJointOutputs:
    device = torch.device(args.device)
    max_tokens = int(checkpoint_config['max_tokens'])
    feature_mode = str(checkpoint_config['feature_mode'])
    latent_dims = int(checkpoint_config['latent_dims'])
    active_dims = int(checkpoint_config['student_active_dims'])
    examples = [
        TextAtomExample(
            record_id=row.record_id,
            text=row.text,
            kind=1,
            dimensions=[],
            weights=[],
        )
        for row in context.queries
    ]
    dataset = TextAtomDataset(
        examples,
        vocab=vocab,
        max_tokens=max_tokens,
        feature_mode=feature_mode,
    )
    collator = TextAtomCollator(dataset)
    df_cost = latent_df_cost(context.doc_latents, latent_dims=latent_dims).to(device)
    latents: list[LatentRecord] = []
    bm25_scales: dict[str, float] = {}
    sae_scales: dict[str, float] = {}
    residuals: dict[str, float] = {}
    model.eval()
    head.eval()
    with torch.no_grad():
        for example in examples:
            batch = collator([example])
            token_tensor = batch['token_ids'].to(device)
            kinds = batch['kinds'].to(device)
            support_logits, value_pred = model(token_tensor, kinds)
            query_soft = torch.sigmoid(support_logits) * value_pred
            bm25_rows = context.bm25_rankings.get(example.record_id, [])
            bm25_scores = [score for _doc_id, score in bm25_rows]
            query_len, bm25_conc = static_features(
                query_text=example.text,
                bm25_scores=bm25_scores,
            )
            features = joint_features(
                query_soft=query_soft,
                query_len=query_len,
                bm25_conc=bm25_conc,
                df_cost=df_cost,
            )
            bm25_scale, sae_scale, residual = head(features)
            k = min(active_dims, latent_dims)
            _scores, indices = torch.topk(support_logits, k=k, dim=1)
            values = torch.gather(value_pred, dim=1, index=indices)
            pairs = sorted(
                (
                    (int(dim), float(weight))
                    for dim, weight in zip(
                        indices.cpu().tolist()[0],
                        values.cpu().tolist()[0],
                    )
                    if weight > 0.0
                ),
                key=lambda item: item[0],
            )
            weights = [weight for _dim, weight in pairs]
            bm25 = float(bm25_scale[0].cpu())
            sae = float(sae_scale[0].cpu())
            res = float(residual[0].cpu())
            latents.append(
                LatentRecord(
                    record_id=example.record_id,
                    dimensions=[dim for dim, _weight in pairs],
                    weights=weights,
                    norm=math.sqrt(sum(weight * weight for weight in weights)),
                    metadata={
                        'source': 'm31_joint_final_ranking',
                        'bm25_scale': bm25,
                        'sae_scale': sae,
                        'residual_gate': res,
                    },
                )
            )
            bm25_scales[example.record_id] = bm25
            sae_scales[example.record_id] = sae
            residuals[example.record_id] = res
    return QueryJointOutputs(
        latents=latents,
        bm25_scales=bm25_scales,
        sae_scales=sae_scales,
        residuals=residuals,
    )


def scaled_rankings(
    *,
    context: DatasetContext,
    outputs: QueryJointOutputs,
    args: argparse.Namespace,
) -> Rankings:
    latents_by_id = {row.record_id: row for row in outputs.latents}
    rankings: Rankings = {}
    for query in context.queries:
        latent = latents_by_id.get(query.record_id)
        if latent is None:
            continue
        rankings[query.record_id] = scan_query(
            documents=context.documents,
            query=query,
            query_latent=latent,
            postings=context.teacher_postings,
            combos=(('bm25', 'sae'),),
            weights={
                'bm25': outputs.bm25_scales.get(query.record_id, args.base_bm25_scale),
                'sae': outputs.sae_scales.get(query.record_id, args.base_sae_scale),
            },
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
        )['bm25+sae']
    return rankings


def evaluate(
    *,
    model: TextAtomEncoder,
    head: JointWeightHead,
    vocab: dict[str, int],
    contexts: dict[str, DatasetContext],
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    physical_results: dict[str, dict[str, dict[str, float]]] = {}
    for dataset, context in contexts.items():
        outputs = encode_outputs(
            model=model,
            head=head,
            vocab=vocab,
            context=context,
            checkpoint_config=checkpoint_config,
            args=args,
        )
        output_dir = args.output_dir / dataset
        ensure_dir(output_dir)
        write_latent_records(output_dir / 'm31_query_latents.jsonl', outputs.latents)
        rankings: dict[str, Rankings] = {
            'bm25': context.bm25_rankings,
            'teacher_fixed_doc': context.teacher_rankings,
            'm31_calibrated': scaled_rankings(
                context=context,
                outputs=outputs,
                args=args,
            ),
        }
        physical: dict[str, dict[str, float]] = {}
        sae_postings = {
            key: value
            for key, value in context.teacher_postings.items()
            if key[0] == 'sae'
        }
        for weight in parse_float_csv(args.student_sae_weight_grid):
            name = f'm31_fixed_w{format_weight(weight)}'
            rankings[name] = {}
            latents_by_id = {row.record_id: row for row in outputs.latents}
            for query in context.queries:
                rankings[name][query.record_id] = scan_query(
                    documents=context.documents,
                    query=query,
                    query_latent=latents_by_id[query.record_id],
                    postings=context.teacher_postings,
                    combos=(('bm25', 'sae'),),
                    weights={'bm25': args.base_bm25_scale, 'sae': weight},
                    final_k=args.top_k,
                    bm25_mode=args.bm25_mode,
                )['bm25+sae']
            physical[name] = trace_candidate_counts(
                queries=context.queries,
                query_latents=outputs.latents,
                bm25_postings=context.bm25_postings,
                sae_postings=sae_postings,
            )
        physical['m31_calibrated'] = trace_candidate_counts(
            queries=context.queries,
            query_latents=outputs.latents,
            bm25_postings=context.bm25_postings,
            sae_postings=sae_postings,
        )
        physical['teacher_fixed_doc'] = trace_candidate_counts(
            queries=context.queries,
            query_latents=context.query_latents,
            bm25_postings=context.bm25_postings,
            sae_postings=sae_postings,
        )
        current = current_student_rankings(context=context, args=args)
        if current is not None:
            rankings['m29_checkpoint'] = current
        metrics = {
            source: metric_row(rows, context.queries, context.quality_qrels)
            for source, rows in rankings.items()
        }
        results[dataset] = {
            'dataset': dataset,
            'stats': {
                'documents': len(context.documents),
                'queries': len(context.queries),
                'qrel_pairs': sum(
                    len(qrel) for qrel in context.quality_qrels.values()
                ),
            },
            'metrics': metrics,
            'physical': physical,
            'scale_summary': {
                'bm25_mean': statistics.fmean(outputs.bm25_scales.values()),
                'bm25_min': min(outputs.bm25_scales.values()),
                'bm25_max': max(outputs.bm25_scales.values()),
                'sae_mean': statistics.fmean(outputs.sae_scales.values()),
                'sae_min': min(outputs.sae_scales.values()),
                'sae_max': max(outputs.sae_scales.values()),
            },
        }
        physical_results[dataset] = physical
    sources = sorted({s for r in results.values() for s in r['metrics']})
    means = {
        source: {
            metric: statistics.fmean(
                r['metrics'][source][metric]
                for r in results.values()
                if source in r['metrics']
            )
            for metric in METRIC_KEYS
        }
        for source in sources
    }
    physical_means = {
        source: {
            key: statistics.fmean(
                r[source][key]
                for r in physical_results.values()
                if source in r
            )
            for key in ['candidate_docs', 'bm25_postings', 'sae_postings']
        }
        for source in sorted({s for r in physical_results.values() for s in r})
    }
    return {
        'results': results,
        'means': means,
        'physical_means': physical_means,
    }


def lodo_rows(source: str, results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for heldout, result in results.items():
        remaining = [
            other['metrics'][source]
            for name, other in results.items()
            if name != heldout and source in other['metrics']
        ]
        train_side_mean = {
            metric: statistics.fmean(row[metric] for row in remaining)
            for metric in METRIC_KEYS
        } if remaining else {}
        rows.append(
            {
                'heldout': heldout,
                'heldout_metrics': result['metrics'][source],
                'train_side_mean': train_side_mean,
            }
        )
    return rows


def decide(
    *,
    means: dict[str, dict[str, float]],
    results: dict[str, Any],
    collapse_aware: bool,
) -> dict[str, Any]:
    teacher = means['teacher_fixed_doc']
    candidates = [
        source
        for source in means
        if source.startswith('m31_')
    ]

    def score(source: str) -> tuple[float, float, float]:
        row = means[source]
        collapses = source_collapses(source=source, results=results)
        quality = row['ndcg@10'] + row['map@100'] + 0.25 * row['mrr@20']
        if collapse_aware:
            quality -= 0.10 * len(collapses)
            if collapses:
                quality += min(c['delta_vs_teacher'] for c in collapses)
        return quality, row['ndcg@10'], row['map@100']

    best_source = max(candidates, key=score)
    best = means[best_source]
    gap = {metric: best[metric] - teacher[metric] for metric in METRIC_KEYS}
    collapses = source_collapses(source=best_source, results=results)
    pass_gate = (
        gap['recall@100'] >= -0.010
        and gap['mrr@20'] >= -0.015
        and gap['ndcg@10'] >= -0.025
        and gap['map@100'] >= -0.025
        and not collapses
    )
    return {
        'decision': 'm31_query_side_pass' if pass_gate else 'm31_failed_gate',
        'best_source': best_source,
        'gap_to_teacher': gap,
        'dataset_collapses': collapses,
        'lodo': lodo_rows(best_source, results),
    }


def save_checkpoint(
    *,
    model: TextAtomEncoder,
    head: JointWeightHead,
    vocab: dict[str, int],
    checkpoint_config: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    ensure_dir(args.output_dir)
    torch.save(
        {
            'config': checkpoint_config,
            'vocab': vocab,
            'state_dict': model.state_dict(),
            'm31_joint_weight_head_state': head.state_dict(),
            'm31': {
                'mode': 'joint_final_ranking_query_side',
                'teacher_run': args.teacher_run,
                'source_checkpoint': str(args.checkpoint),
                'freeze_query_encoder': args.freeze_query_encoder,
            },
        },
        args.output_dir / 'm31_joint_final_ranking_student.pt',
    )


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M31 Joint Final-Ranking Query-Side Training',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `decision`: `{payload['decision']['decision']}`",
        f"- `best_source`: `{payload['decision']['best_source']}`",
        f"- `freeze_query_encoder`: `{payload['config']['freeze_query_encoder']}`",
        '',
        '## Data Scope',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| Train datasets | {payload['train_data_scope']['datasets']} |",
        f"| Train documents | {payload['train_data_scope']['documents']} |",
        f"| Train queries | {payload['train_data_scope']['queries']} |",
        f"| Train qrel pairs | {payload['train_data_scope']['qrel_pairs']} |",
        f"| Eval datasets | {payload['eval_data_scope']['datasets']} |",
        f"| Eval documents | {payload['eval_data_scope']['documents']} |",
        f"| Eval queries | {payload['eval_data_scope']['queries']} |",
        f"| Eval qrel pairs | {payload['eval_data_scope']['qrel_pairs']} |",
        '',
        '## Full15 Mean Quality',
        '',
        '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(payload['means'].items()):
        lines.append(
            f'| `{source}` | {row["recall@100"]:.4f} | '
            f'{row["mrr@20"]:.4f} | {row["ndcg@10"]:.4f} | '
            f'{row["map@100"]:.4f} |'
        )
    lines.extend(
        [
            '',
            '## Physical Cost',
            '',
            '| Source | Candidate docs | BM25 postings | SAE postings |',
            '| --- | ---: | ---: | ---: |',
        ]
    )
    for source, row in sorted(payload['physical_means'].items()):
        lines.append(
            f'| `{source}` | {row["candidate_docs"]:.1f} | '
            f'{row["bm25_postings"]:.1f} | {row["sae_postings"]:.1f} |'
        )
    lines.extend(
        [
            '',
            '## Collapse Table',
            '',
            '| Dataset | Metric | Delta vs teacher | Candidate | Teacher |',
            '| --- | --- | ---: | ---: | ---: |',
        ]
    )
    for row in payload['decision']['dataset_collapses']:
        lines.append(
            f'| `{row["dataset"]}` | `{row["metric"]}` | '
            f'{row["delta_vs_teacher"]:.4f} | {row["candidate"]:.4f} | '
            f'{row["teacher"]:.4f} |'
        )
    lines.extend(
        [
            '',
            '## LODO Sensitivity',
            '',
            '| Heldout | Recall@100 | NDCG@10 | MAP@100 |',
            '| --- | ---: | ---: | ---: |',
        ]
    )
    for row in payload['decision']['lodo']:
        metrics = row['heldout_metrics']
        lines.append(
            f'| `{row["heldout"]}` | {metrics["recall@100"]:.4f} | '
            f'{metrics["ndcg@10"]:.4f} | {metrics["map@100"]:.4f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def data_scope(contexts: dict[str, DatasetContext]) -> dict[str, int]:
    return {
        'datasets': len(contexts),
        'documents': sum(len(context.documents) for context in contexts.values()),
        'queries': sum(len(context.queries) for context in contexts.values()),
        'qrel_pairs': sum(
            len(qrel)
            for context in contexts.values()
            for qrel in context.quality_qrels.values()
        ),
    }


def args_with_data_root(args: argparse.Namespace, data_root: Path) -> argparse.Namespace:
    values = vars(args).copy()
    values['data_root'] = data_root
    return argparse.Namespace(**values)


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    ensure_dir(args.output_dir)
    args.qrel_target_boost = 0.0
    args.query_input_prefix = ''
    args.query_style_prefixes = False
    args.bm25_weight = args.base_bm25_scale
    device = torch.device(args.device)
    model, vocab, checkpoint_config = load_checkpoint(args.checkpoint, device=device)
    head = JointWeightHead().to(device)
    train_data_root = args.train_data_root or args.data_root
    eval_data_root = args.eval_data_root or args.data_root
    train_args = args_with_data_root(args, train_data_root)
    eval_args = args_with_data_root(args, eval_data_root)
    train_datasets = args.train_datasets or args.datasets
    train_contexts = {
        dataset: build_context(dataset=dataset, args=train_args)
        for dataset in train_datasets
    }
    eval_contexts = {
        dataset: build_context(dataset=dataset, args=eval_args)
        for dataset in args.datasets
    }
    examples: list[Any] = []
    for dataset in train_datasets:
        current = current_student_rankings(
            context=train_contexts[dataset],
            args=train_args,
        )
        examples.extend(
            build_examples(
                context=train_contexts[dataset],
                current_student=current,
                args=train_args,
            )
        )
    if args.train_query_limit > 0:
        examples = examples[: args.train_query_limit]
    training = train_model(
        model=model,
        head=head,
        vocab=vocab,
        contexts=train_contexts,
        examples=examples,
        checkpoint_config=checkpoint_config,
        args=args,
    )
    save_checkpoint(
        model=model,
        head=head,
        vocab=vocab,
        checkpoint_config=checkpoint_config,
        args=args,
    )
    evaluation = evaluate(
        model=model,
        head=head,
        vocab=vocab,
        contexts=eval_contexts,
        checkpoint_config=checkpoint_config,
        args=eval_args,
    )
    decision = decide(
        means=evaluation['means'],
        results=evaluation['results'],
        collapse_aware=args.collapse_aware_selection,
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'datasets': args.datasets,
            'train_datasets': train_datasets,
            'train_data_root': str(train_data_root),
            'eval_data_root': str(eval_data_root),
            'teacher_run': args.teacher_run,
            'checkpoint': str(args.checkpoint),
            'freeze_query_encoder': args.freeze_query_encoder,
            'collapse_aware_selection': args.collapse_aware_selection,
            'epochs': args.epochs,
            'bm25_preserve_weight': args.bm25_preserve_weight,
            'qrel_loss_weight': args.qrel_loss_weight,
        },
        'data_scope': data_scope(eval_contexts),
        'train_data_scope': data_scope(train_contexts),
        'eval_data_scope': data_scope(eval_contexts),
        'training': training,
        'decision': decision,
        'means': evaluation['means'],
        'physical_means': evaluation['physical_means'],
        'results': evaluation['results'],
    }
    write_json(args.output_dir / 'm31_joint_final_ranking_train.json', payload)
    render_markdown(payload, args.output_dir / 'm31_joint_final_ranking_train.md')
    print(f'wrote M31 joint final-ranking -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
