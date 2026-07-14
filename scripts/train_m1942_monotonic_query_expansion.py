#!/usr/bin/env python3
"""Train the bounded M1942 additive query-posting expansion head."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m1918_parent_response_canary as m1918  # noqa: E402
import train_m1940_clear_residual_canary as m1940  # noqa: E402
import train_m1941_asymmetric_query_residual as m1941  # noqa: E402


SCHEMA = 'm1942_monotonic_query_expansion_v1'
PARENT = 'm1914'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', choices=(PARENT,), default=PARENT)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--heldout-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--candidate-count', type=int, default=8)
    parser.add_argument('--head-rank', type=int, default=16)
    parser.add_argument('--residual-dimensions', type=int, default=8)
    parser.add_argument('--residual-offset', type=float, default=-6.0)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--parent-weight', type=float, default=1.0)
    parser.add_argument('--support-weight', type=float, default=0.50)
    parser.add_argument('--residual-weight', type=float, default=0.20)
    parser.add_argument('--selective-pplx-weight', type=float, default=0.05)
    parser.add_argument('--df-weight', type=float, default=0.01)
    parser.add_argument('--base-margin', type=float, default=0.20)
    parser.add_argument('--residual-strength', type=float, default=0.50)
    parser.add_argument('--maximum-extra-margin', type=float, default=2.0)
    parser.add_argument('--df-probe-documents', type=int, default=256)
    parser.add_argument(
        '--eval-steps',
        default='0,128,256,512,768,1024',
    )
    parser.add_argument('--eval-batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1942)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1942')
    parser.add_argument(
        '--clearml-task',
        default='m1942-monotonic-query-expansion',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1942-train] {message}', flush=True)


class MonotonicResidualHead(torch.nn.Module):
    """Add a bounded set of new query postings without editing the parent."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        *,
        rank: int,
        dimensions: int,
        offset: float,
        vocabulary_mask: torch.Tensor,
    ) -> None:
        super().__init__()
        if dimensions <= 0 or dimensions >= vocab_size:
            raise ValueError('invalid residual posting budget')
        self.down = torch.nn.Linear(hidden_size, rank, bias=False)
        self.up = torch.nn.Linear(rank, vocab_size, bias=False)
        self.dimensions = dimensions
        self.offset = offset
        self.register_buffer('vocabulary_mask', vocabulary_mask.float())
        torch.nn.init.xavier_uniform_(self.down.weight)
        torch.nn.init.zeros_(self.up.weight)

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor,
        parent_queries: torch.Tensor,
    ) -> torch.Tensor:
        raw = self.up(torch.tanh(self.down(hidden)))
        token_mask = attention_mask.unsqueeze(-1).to(raw.dtype)
        soft = functional.softplus(raw + self.offset)
        pooled = soft.mul(token_mask).amax(dim=1).float()
        pooled = pooled * self.vocabulary_mask
        pooled = pooled * (parent_queries == 0.0).to(pooled.dtype)
        values, indices = torch.topk(pooled, self.dimensions, dim=1)
        hard = torch.zeros_like(pooled).scatter(1, indices, values)
        if self.training:
            return hard.detach() + pooled - pooled.detach()
        return hard


def frozen_query_features(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_length, active_dims, power, scale = m1918.side_config(
        PARENT,
        'query',
    )
    if active_dims is None:
        raise RuntimeError('M1942 requires a fixed parent query support')
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='pt',
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    context = (
        torch.autocast(device_type='cuda', dtype=torch.bfloat16)
        if device.type == 'cuda'
        else torch.autocast(device_type='cpu', enabled=False)
    )
    with torch.no_grad(), context:
        model_args = m1918.model_inputs(model, encoded)
        outputs = model(
            **model_args,
            output_hidden_states=True,
            return_dict=True,
        )
        mask = encoded['attention_mask'].unsqueeze(-1).to(outputs.logits.dtype)
        impacts = outputs.logits.mul(mask).relu().log1p().amax(dim=1).float()
        values, indices = torch.topk(impacts, active_dims, dim=1)
        values = values.pow(power).mul(scale)
        parent_queries = torch.zeros_like(impacts).scatter(1, indices, values)
        hidden = outputs.hidden_states[-1].detach()
    return parent_queries, hidden, encoded['attention_mask']


def query_surfaces(
    head: MonotonicResidualHead | None,
    frozen: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    parent_queries, hidden, attention_mask = frozen_query_features(
        frozen,
        tokenizer,
        [str(row['query']) for row in rows],
        device=device,
    )
    with torch.no_grad():
        documents = m1918.pooled_impacts(
            frozen,
            tokenizer,
            m1941.document_texts(rows),
            parent=PARENT,
            side='document',
            device=device,
        ).reshape(len(rows), len(rows[0]['candidates']), -1)
    residual = (
        torch.zeros_like(parent_queries)
        if head is None
        else head(hidden, attention_mask, parent_queries)
    )
    queries = parent_queries + residual
    scores = torch.einsum('bv,bcv->bc', queries, documents)
    parent_scores = torch.einsum('bv,bcv->bc', parent_queries, documents)
    return (
        scores.float(),
        parent_scores.float(),
        queries.float(),
        parent_queries.float(),
        residual.float(),
        documents.float(),
    )


@torch.no_grad()
def evaluate(
    head: MonotonicResidualHead | None,
    frozen: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    document_df: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    frozen.eval()
    was_training = bool(head is not None and head.training)
    if head is not None:
        head.eval()
    all_scores = []
    all_parent_scores = []
    all_pplx_scores = []
    all_labels = []
    all_queries = []
    all_parent_queries = []
    all_residuals = []
    all_documents = []
    subsets = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        surfaces = query_surfaces(
            head,
            frozen,
            tokenizer,
            batch,
            device=device,
        )
        scores, parent_scores, queries, parents, residuals, documents = surfaces
        all_scores.append(scores.cpu())
        all_parent_scores.append(parent_scores.cpu())
        all_pplx_scores.append(torch.tensor([row['pplx_scores'] for row in batch]))
        all_labels.append(torch.tensor([row['labels'] for row in batch]))
        all_queries.append(queries.cpu())
        all_parent_queries.append(parents.cpu())
        all_residuals.append(residuals.cpu())
        all_documents.append(documents.flatten(0, 1).cpu())
        subsets.extend(str(row['subset']) for row in batch)
    if head is not None and was_training:
        head.train()

    scores = torch.cat(all_scores).float()
    parent_scores = torch.cat(all_parent_scores).float()
    pplx_scores = torch.cat(all_pplx_scores).float()
    labels = torch.cat(all_labels).long()
    queries = torch.cat(all_queries).float()
    parent_queries = torch.cat(all_parent_queries).float()
    residuals = torch.cat(all_residuals).float()
    documents = torch.cat(all_documents).float()
    score_array = scores.numpy()
    parent_array = parent_scores.numpy()
    label_array = labels.numpy()
    margins = np.asarray([
        float(m1940.row_margin(row_scores, row_labels))
        for row_scores, row_labels in zip(scores, labels, strict=True)
    ])
    parent_margins = np.asarray([
        float(m1940.row_margin(row_scores, row_labels))
        for row_scores, row_labels in zip(parent_scores, labels, strict=True)
    ])
    subset_metrics = {}
    subset_residual = {}
    for subset in sorted(set(subsets)):
        indices = np.asarray(
            [index for index, value in enumerate(subsets) if value == subset],
            dtype=np.int64,
        )
        subset_metrics[subset] = m1918.label_metrics(
            score_array[indices],
            label_array[indices],
        )
        subset_residual[subset] = m1940.margin_summary(
            margins[indices],
            [rows[index] for index in indices],
        )
    parent_top = parent_array.argmax(axis=1)
    current_top = score_array.argmax(axis=1)
    eligible = label_array[np.arange(len(label_array)), parent_top] == 1
    retention = (
        float(
            np.mean(
                label_array[np.arange(len(label_array)), current_top][eligible]
                == 1
            )
        )
        if np.any(eligible)
        else 1.0
    )
    return {
        'label': m1918.label_metrics(score_array, label_array),
        'parent_label': m1918.label_metrics(parent_array, label_array),
        'parent_kl': float(m1918.candidate_kl(scores, parent_scores).item()),
        'pplx_kl': float(m1918.candidate_kl(scores, pplx_scores).item()),
        'parent_top1_agreement': float(
            (scores.argmax(dim=1) == parent_scores.argmax(dim=1)).float().mean()
        ),
        'parent_positive_top1_retention': retention,
        'support_cosine': float(
            functional.cosine_similarity(queries, parent_queries, dim=1).mean()
        ),
        'cost': {
            'queries': m1918.cost_metrics(queries),
            'documents': m1918.cost_metrics(documents),
            'residual_queries': m1918.cost_metrics(residuals),
            'df_weighted_query_load': m1941.df_weighted_query_load(
                queries,
                document_df,
            ),
        },
        'residual': m1940.margin_summary(margins, rows),
        'parent_residual': m1940.margin_summary(parent_margins, rows),
        'subsets': subset_metrics,
        'subset_residual': subset_residual,
        'finite': bool(torch.isfinite(scores).all()),
    }


def checkpoint_gate(
    metrics: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    step: int,
) -> dict[str, Any]:
    gate = m1940.checkpoint_gate(metrics, baseline, step=step)
    query_load_ratio = (
        metrics['cost']['df_weighted_query_load']
        / max(baseline['cost']['df_weighted_query_load'], 1.0e-12)
    )
    query_support_ratio = (
        metrics['cost']['queries']['mean_nonzero']
        / max(baseline['cost']['queries']['mean_nonzero'], 1.0e-12)
    )
    document_exact = all(
        metrics['cost']['documents'][name] == baseline['cost']['documents'][name]
        for name in ('mean_nonzero', 'max_df_ratio', 'flops')
    )
    gate.update({
        'query_load_ratio': query_load_ratio,
        'query_support_ratio': query_support_ratio,
        'query_cost_pass': (
            query_load_ratio <= 1.10 and query_support_ratio <= 1.20
        ),
        'document_exact_pass': document_exact,
    })
    gate['pass'] = bool(
        gate['pass']
        and gate['query_cost_pass']
        and gate['document_exact_pass']
    )
    return gate


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    eval_steps = m1918.parse_eval_steps(args.eval_steps, args.steps)
    args.output_dir.mkdir(parents=True)
    m1918.set_seed(args.seed)
    task = m1918.init_clearml(args)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    training_rows, heldout_rows, bm25 = m1940.prepare_rows(
        args.train_data,
        args.heldout_data,
        args.candidate_count,
    )
    error_magnitudes = [
        abs(float(row['bm25_margin']))
        for row in training_rows
        if float(row['bm25_margin']) <= 0.0
    ]
    bm25_scale = max(float(np.median(error_magnitudes)), 1.0e-3)
    schedule = m1940.stratified_training_order(
        training_rows,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    tokenizer, frozen = m1918.load_parent_model(args.model_path, device)
    frozen.eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    vocabulary_mask = torch.ones(
        int(frozen.config.vocab_size),
        dtype=torch.float32,
    )
    vocabulary_mask[tokenizer.all_special_ids] = 0.0
    head = MonotonicResidualHead(
        int(frozen.config.hidden_size),
        int(frozen.config.vocab_size),
        rank=args.head_rank,
        dimensions=args.residual_dimensions,
        offset=args.residual_offset,
        vocabulary_mask=vocabulary_mask,
    ).to(device)
    trainable_parameters = list(head.parameters())
    trainable_count = sum(item.numel() for item in trainable_parameters)
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    probe_documents = []
    seen = set()
    for row in training_rows:
        for text in m1941.document_texts([row]):
            if text not in seen:
                seen.add(text)
                probe_documents.append(text)
            if len(probe_documents) >= args.df_probe_documents:
                break
        if len(probe_documents) >= args.df_probe_documents:
            break
    document_df = m1918.corpus_df(
        frozen,
        tokenizer,
        probe_documents,
        parent=PARENT,
        device=device,
    ).cpu()
    baseline = evaluate(
        None,
        frozen,
        tokenizer,
        heldout_rows,
        document_df=document_df,
        device=device,
        batch_size=args.eval_batch_size,
    )
    log(
        f"baseline rescue={baseline['residual']['rescue_rate_given_bm25_error']:.6f} "
        f"harm={baseline['residual']['harm_rate_given_bm25_correct']:.6f}"
    )
    evaluations = [{
        'step': 0,
        'metrics': baseline,
        'gate': checkpoint_gate(baseline, baseline, step=0),
        'pass': False,
    }]
    best = None
    loss_totals: dict[str, float] = defaultdict(float)
    df_weights = torch.square(document_df.to(device))
    for step, indices in enumerate(schedule, start=1):
        head.train()
        batch = [training_rows[index] for index in indices]
        scores, parent_scores, queries, parents, residuals, _documents = (
            query_surfaces(
                head,
                frozen,
                tokenizer,
                batch,
                device=device,
            )
        )
        labels = torch.tensor(
            [row['labels'] for row in batch],
            dtype=torch.long,
            device=device,
        )
        pplx_scores = torch.tensor(
            [row['pplx_scores'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        bm25_margins = torch.tensor(
            [row['bm25_margin'] for row in batch],
            dtype=torch.float32,
            device=device,
        )
        pplx_mask = torch.tensor(
            [row['selective_pplx'] for row in batch],
            dtype=torch.bool,
            device=device,
        )
        losses = {
            'parent': m1918.candidate_kl(scores, parent_scores),
            'support': m1941.query_support_loss(queries, parents),
            'residual': m1940.residual_pairwise_loss(
                scores,
                labels,
                bm25_margins,
                bm25_scale=bm25_scale,
                base_margin=args.base_margin,
                strength=args.residual_strength,
                maximum_extra_margin=args.maximum_extra_margin,
            ),
            'selective_pplx': m1940.selective_pplx_loss(
                scores,
                pplx_scores,
                pplx_mask,
            ),
            'df': torch.sum(residuals.mean(dim=0) * df_weights),
        }
        total = (
            args.parent_weight * losses['parent']
            + args.support_weight * losses['support']
            + args.residual_weight * losses['residual']
            + args.selective_pplx_weight * losses['selective_pplx']
            + args.df_weight * losses['df']
        )
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters, args.max_grad_norm)
        optimizer.step()
        loss_totals['total'] += float(total.detach())
        for name, loss in losses.items():
            loss_totals[name] += float(loss.detach())
        if step not in eval_steps:
            continue
        metrics = evaluate(
            head,
            frozen,
            tokenizer,
            heldout_rows,
            document_df=document_df,
            device=device,
            batch_size=args.eval_batch_size,
        )
        gate = checkpoint_gate(metrics, baseline, step=step)
        evaluation = {
            'step': step,
            'metrics': metrics,
            'gate': gate,
            'pass': gate['pass'],
            'mean_training_losses': {
                name: value / step for name, value in loss_totals.items()
            },
        }
        evaluations.append(evaluation)
        log(
            f"step={step} rescue={metrics['residual']['rescue_rate_given_bm25_error']:.6f} "
            f"harm={metrics['residual']['harm_rate_given_bm25_correct']:.6f} "
            f"pair={metrics['label']['pairwise_accuracy']:.6f} "
            f"query_load={gate['query_load_ratio']:.6f} pass={gate['pass']}"
        )
        if gate['pass'] and (
            best is None
            or gate['macro_rescue_gain'] > best['gate']['macro_rescue_gain']
        ):
            best = evaluation
            temporary = args.output_dir / 'checkpoint-selected.pt.tmp'
            torch.save(
                {
                    'schema': SCHEMA,
                    'step': step,
                    'gate': gate,
                    'head_state_dict': {
                        name: value.detach().cpu()
                        for name, value in head.state_dict().items()
                    },
                },
                temporary,
            )
            temporary.replace(args.output_dir / 'checkpoint-selected.pt')
        if task is not None:
            logger = task.get_logger()
            logger.report_scalar(
                'heldout',
                'bm25_error_rescue',
                metrics['residual']['rescue_rate_given_bm25_error'],
                step,
            )
            logger.report_scalar(
                'heldout',
                'query_load_ratio',
                gate['query_load_ratio'],
                step,
            )

    payload = {
        'schema': SCHEMA,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'train_rows': len(training_rows),
            'heldout_rows': len(heldout_rows),
            'balanced_row_exposures': args.steps * args.batch_size,
            'bm25_unique_documents': bm25.document_count,
            'bm25_scale': bm25_scale,
            'df_probe_documents': len(probe_documents),
        },
        'trainable': {
            'role': 'monotonic_additive_query_head',
            'parameter_count': trainable_count,
            'frozen_parent_parameter_count': sum(
                item.numel() for item in frozen.parameters()
            ),
        },
        'evaluations': evaluations,
        'selected_step': None if best is None else best['step'],
        'decision': (
            'authorize_native_m1942_query_expansion_replay'
            if best is not None
            else 'reject_and_close_candidate_residual_family'
        ),
        'clearml_task_id': None if task is None else task.id,
    }
    atomic_write_json(args.output_dir / 'summary.json', payload)
    if task is not None:
        task.close()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
