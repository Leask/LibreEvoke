#!/usr/bin/env python3
"""Train M1941 with frozen documents and an asymmetric residual query path."""

from __future__ import annotations

import argparse
import copy
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m1918_parent_response_canary as m1918  # noqa: E402
import train_m1940_clear_residual_canary as m1940  # noqa: E402


SCHEMA = 'm1941_asymmetric_query_residual_v1'
PARENT = 'm1914'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', choices=(PARENT,), default=PARENT)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--heldout-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--candidate-count', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=5.0e-6)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--parent-weight', type=float, default=1.0)
    parser.add_argument('--support-weight', type=float, default=0.50)
    parser.add_argument('--residual-weight', type=float, default=0.20)
    parser.add_argument('--selective-pplx-weight', type=float, default=0.05)
    parser.add_argument('--base-margin', type=float, default=0.20)
    parser.add_argument('--residual-strength', type=float, default=0.50)
    parser.add_argument('--maximum-extra-margin', type=float, default=2.0)
    parser.add_argument('--df-probe-documents', type=int, default=256)
    parser.add_argument('--eval-steps', default='0,32,64,128,256')
    parser.add_argument('--eval-batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1941)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1941')
    parser.add_argument('--clearml-task', default='m1941-query-residual')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1941-train] {message}', flush=True)


def document_texts(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return [
        str(item['text'])
        if not item.get('title')
        else f"{item['title']}\n{item['text']}"
        for row in rows
        for item in row['candidates']
    ]


def query_only_surfaces(
    model: Any,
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
]:
    queries = m1918.pooled_impacts(
        model,
        tokenizer,
        [str(row['query']) for row in rows],
        parent=PARENT,
        side='query',
        device=device,
    )
    with torch.no_grad():
        parent_queries = m1918.pooled_impacts(
            frozen,
            tokenizer,
            [str(row['query']) for row in rows],
            parent=PARENT,
            side='query',
            device=device,
        )
        documents = m1918.pooled_impacts(
            frozen,
            tokenizer,
            document_texts(rows),
            parent=PARENT,
            side='document',
            device=device,
        ).reshape(len(rows), len(rows[0]['candidates']), -1)
    scores = torch.einsum('bv,bcv->bc', queries, documents)
    parent_scores = torch.einsum('bv,bcv->bc', parent_queries, documents)
    return (
        scores.float(),
        parent_scores.float(),
        queries.float(),
        parent_queries.float(),
        documents.float(),
    )


def query_support_loss(
    queries: torch.Tensor,
    parent_queries: torch.Tensor,
) -> torch.Tensor:
    return 1.0 - torch.nn.functional.cosine_similarity(
        queries,
        parent_queries,
        dim=1,
    ).mean()


def df_weighted_query_load(
    queries: torch.Tensor,
    document_df: torch.Tensor,
) -> float:
    mean_impact = queries.mean(dim=0)
    return float(torch.sum(mean_impact * torch.square(document_df)).item())


@torch.no_grad()
def evaluate(
    model: Any,
    frozen: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    document_df: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    frozen.eval()
    current_scores = []
    parent_scores = []
    pplx_scores = []
    labels = []
    query_values = []
    parent_query_values = []
    document_values = []
    subsets = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        scores, frozen_scores, queries, frozen_queries, documents = (
            query_only_surfaces(
                model,
                frozen,
                tokenizer,
                batch,
                device=device,
            )
        )
        current_scores.append(scores.cpu())
        parent_scores.append(frozen_scores.cpu())
        pplx_scores.append(torch.tensor([row['pplx_scores'] for row in batch]))
        labels.append(torch.tensor([row['labels'] for row in batch]))
        query_values.append(queries.cpu())
        parent_query_values.append(frozen_queries.cpu())
        document_values.append(documents.flatten(0, 1).cpu())
        subsets.extend(str(row['subset']) for row in batch)

    scores = torch.cat(current_scores).float()
    frozen_scores = torch.cat(parent_scores).float()
    dense_scores = torch.cat(pplx_scores).float()
    label_values = torch.cat(labels).long()
    query_surface = torch.cat(query_values).float()
    parent_query_surface = torch.cat(parent_query_values).float()
    document_surface = torch.cat(document_values).float()
    score_array = scores.numpy()
    frozen_array = frozen_scores.numpy()
    label_array = label_values.numpy()
    margins = np.asarray([
        float(m1940.row_margin(row_scores, row_labels))
        for row_scores, row_labels in zip(scores, label_values, strict=True)
    ])
    frozen_margins = np.asarray([
        float(m1940.row_margin(row_scores, row_labels))
        for row_scores, row_labels in zip(frozen_scores, label_values, strict=True)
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
    parent_top = frozen_array.argmax(axis=1)
    current_top = score_array.argmax(axis=1)
    eligible = label_array[np.arange(len(label_array)), parent_top] == 1
    retention = (
        float(np.mean(label_array[np.arange(len(label_array)), current_top][eligible] == 1))
        if np.any(eligible)
        else 1.0
    )
    return {
        'label': m1918.label_metrics(score_array, label_array),
        'parent_label': m1918.label_metrics(frozen_array, label_array),
        'parent_kl': float(m1918.candidate_kl(scores, frozen_scores).item()),
        'pplx_kl': float(m1918.candidate_kl(scores, dense_scores).item()),
        'parent_top1_agreement': float(
            (scores.argmax(dim=1) == frozen_scores.argmax(dim=1)).float().mean()
        ),
        'parent_positive_top1_retention': retention,
        'support_cosine': float(
            torch.nn.functional.cosine_similarity(
                query_surface,
                parent_query_surface,
                dim=1,
            ).mean()
        ),
        'cost': {
            'queries': m1918.cost_metrics(query_surface),
            'documents': m1918.cost_metrics(document_surface),
            'df_weighted_query_load': df_weighted_query_load(
                query_surface,
                document_df,
            ),
        },
        'residual': m1940.margin_summary(margins, rows),
        'parent_residual': m1940.margin_summary(frozen_margins, rows),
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
    gate['query_load_ratio'] = query_load_ratio
    gate['query_support_ratio'] = query_support_ratio
    gate['query_cost_pass'] = (
        query_load_ratio <= 1.10 and query_support_ratio <= 1.20
    )
    gate['pass'] = bool(gate['pass'] and gate['query_cost_pass'])
    return gate


def save_checkpoint(
    path: Path,
    model: Any,
    trainable_names: Sequence[str],
    payload: Mapping[str, Any],
) -> None:
    state = model.state_dict()
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    torch.save(
        {
            'schema': SCHEMA,
            **payload,
            'query_adapter_state_dict': {
                name: state[name].detach().cpu() for name in trainable_names
            },
        },
        temporary,
    )
    temporary.replace(path)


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
    tokenizer, model = m1918.load_parent_model(args.model_path, device)
    frozen = copy.deepcopy(model).eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    trainable_names = m1918.configure_trainable(model, PARENT)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    total_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    probe_documents = []
    seen = set()
    for row in training_rows:
        for text in document_texts([row]):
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
        model,
        frozen,
        tokenizer,
        heldout_rows,
        document_df=document_df,
        device=device,
        batch_size=args.eval_batch_size,
    )
    log(
        f"baseline rescue={baseline['residual']['rescue_rate_given_bm25_error']:.6f} "
        f"harm={baseline['residual']['harm_rate_given_bm25_correct']:.6f} "
        f"query_load={baseline['cost']['df_weighted_query_load']:.6f}"
    )
    evaluations = [{
        'step': 0,
        'metrics': baseline,
        'gate': checkpoint_gate(baseline, baseline, step=0),
        'pass': False,
    }]
    best = None
    loss_totals: dict[str, float] = defaultdict(float)
    for step, indices in enumerate(schedule, start=1):
        model.train()
        batch = [training_rows[index] for index in indices]
        scores, parent_scores, queries, parent_queries, _documents = (
            query_only_surfaces(
                model,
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
            'support': query_support_loss(queries, parent_queries),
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
        }
        total = (
            args.parent_weight * losses['parent']
            + args.support_weight * losses['support']
            + args.residual_weight * losses['residual']
            + args.selective_pplx_weight * losses['selective_pplx']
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
            model,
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
            save_checkpoint(
                args.output_dir / 'checkpoint-selected.pt',
                model,
                trainable_names,
                {'step': step, 'gate': gate},
            )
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
            'bm25_unique_documents': bm25.document_count,
            'bm25_scale': bm25_scale,
            'df_probe_documents': len(probe_documents),
        },
        'trainable': {
            'role': 'query_adapter_only',
            'names': trainable_names,
            'parameter_count': trainable_count,
            'total_parameter_count': total_count,
            'fraction': trainable_count / total_count,
        },
        'evaluations': evaluations,
        'selected_step': None if best is None else best['step'],
        'decision': (
            'authorize_native_m1941_query_adapter_replay'
            if best is not None
            else 'reject_m1941_query_residual'
        ),
        'clearml_task_id': None if task is None else task.id,
    }
    atomic_write_json(args.output_dir / 'summary.json', payload)
    if task is not None:
        task.close()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
