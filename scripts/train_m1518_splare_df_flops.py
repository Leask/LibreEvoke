#!/usr/bin/env python3
"""Run the paired M1518 ordinary-FLOPS or DF-FLOPS mechanism smoke."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from m1518_df_flops import DocumentFrequencyEstimator, df_flops_loss
from m1518_df_flops import flops_loss


@dataclass(frozen=True)
class TrainingConfig:
    mode: str
    seed: int
    max_steps: int
    batch_size: int
    grad_accum: int
    learning_rate: float
    max_length: int
    n_negs: int
    temperature: float
    lambda_q: float
    lambda_d: float
    df_loss_scale: float
    eval_every: int
    eval_samples: int
    eval_batch_size: int
    query_k: int
    document_k: int
    alpha: float
    beta: float


class TeacherDataset(Dataset):
    """Small deterministic JSONL dataset with frozen teacher scores."""

    def __init__(self, path: Path, n_negs: int) -> None:
        self.rows = []
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if len(row['negs']) < n_negs:
                    continue
                if len(row['neg_scores']) < n_negs:
                    continue
                row['negs'] = row['negs'][:n_negs]
                row['neg_scores'] = row['neg_scores'][:n_negs]
                self.rows.append(row)
        if not self.rows:
            raise RuntimeError(f'no complete teacher rows in {path}')

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--external-src', type=Path, required=True)
    parser.add_argument('--adapter-path', type=Path, required=True)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--validation-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=('flops', 'df-flops'), required=True)
    parser.add_argument('--backbone', default='google/gemma-2-2b')
    parser.add_argument('--sae-repo', default='google/gemma-scope-2b-pt-res')
    parser.add_argument('--sae-layer', type=int, default=18)
    parser.add_argument('--sae-width', type=int, default=65)
    parser.add_argument('--sae-l0', type=int, default=116)
    parser.add_argument('--seed', type=int, default=1518)
    parser.add_argument('--max-steps', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--grad-accum', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    parser.add_argument('--max-length', type=int, default=192)
    parser.add_argument('--n-negs', type=int, default=8)
    parser.add_argument('--temperature', type=float, default=50.0)
    parser.add_argument('--lambda-q', type=float, default=1e-4)
    parser.add_argument('--lambda-d', type=float, default=1e-4)
    parser.add_argument('--df-loss-scale', type=float, default=1.0)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--eval-samples', type=int, default=64)
    parser.add_argument('--eval-batch-size', type=int, default=1)
    parser.add_argument('--query-k', type=int, default=40)
    parser.add_argument('--document-k', type=int, default=400)
    parser.add_argument('--alpha', type=float, default=0.10)
    parser.add_argument('--beta', type=float, default=10.0)
    parser.add_argument('--clearml-project')
    parser.add_argument('--clearml-task')
    return parser.parse_args()


def disable_causal_mask(model: torch.nn.Module) -> int:
    """Match the bidirectional M1510 adapter inference surface."""
    changed = 0
    for module in model.modules():
        if hasattr(module, 'is_causal'):
            module.is_causal = False
            changed += 1
    return changed


def kl_distillation_loss(
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Reproduce the independent M1510 teacher-to-student KL."""
    teacher_probability = F.softmax(teacher_scores, dim=-1)
    student_log_probability = F.log_softmax(
        student_scores / temperature,
        dim=-1,
    )
    teacher_log_probability = F.log_softmax(teacher_scores, dim=-1)
    return (
        teacher_probability
        * (teacher_log_probability - student_log_probability)
    ).sum(dim=-1).mean()


def top_k_prune(representations: torch.Tensor, k: int) -> torch.Tensor:
    """Retain exactly the positive TopK inference surface."""
    if k <= 0 or k >= representations.shape[-1]:
        return representations
    values, indices = torch.topk(representations, k, dim=-1)
    output = torch.zeros_like(representations)
    return output.scatter(-1, indices, values)


def compute_student_scores(
    query_representation: torch.Tensor,
    document_representation: torch.Tensor,
    batch_size: int,
    n_negs: int,
) -> torch.Tensor:
    """Score one positive and fixed negatives for every query."""
    positive = document_representation[:batch_size]
    negative = document_representation[batch_size:].view(
        batch_size,
        n_negs,
        -1,
    )
    positive_score = (
        query_representation * positive
    ).sum(dim=-1, keepdim=True)
    negative_score = torch.einsum(
        'bv,bnv->bn',
        query_representation,
        negative,
    )
    return torch.cat((positive_score, negative_score), dim=-1)


def touched_document_ratio(
    query_dimensions: Sequence[Sequence[int]],
    document_dimensions: Sequence[Sequence[int]],
) -> tuple[float, float]:
    """Return mean and p95 candidate touch over a fixed document sample."""
    if not document_dimensions or not query_dimensions:
        return 0.0, 0.0
    postings: dict[int, set[int]] = defaultdict(set)
    for document_index, dimensions in enumerate(document_dimensions):
        for dimension in dimensions:
            postings[int(dimension)].add(document_index)
    ratios = []
    denominator = len(document_dimensions)
    for dimensions in query_dimensions:
        touched: set[int] = set()
        for dimension in dimensions:
            touched.update(postings.get(int(dimension), ()))
        ratios.append(len(touched) / denominator)
    return float(np.mean(ratios)), float(np.percentile(ratios, 95))


def pair_accuracy(scores: torch.Tensor) -> float:
    """Return positive-vs-each-negative accuracy."""
    return float((scores[:, :1] > scores[:, 1:]).float().mean().item())


def score_cosine(current: torch.Tensor, reference: torch.Tensor) -> float:
    """Return flattened score cosine, with a defined zero-vector case."""
    current = current.flatten().float()
    reference = reference.flatten().float()
    denominator = current.norm() * reference.norm()
    if denominator.item() == 0.0:
        return 1.0 if torch.equal(current, reference) else 0.0
    return float(torch.dot(current, reference).item() / denominator.item())


def tokenize(
    tokenizer: Any,
    texts: list[str],
    *,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='pt',
    )
    return {key: value.to(device) for key, value in encoded.items()}


def forward_training_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    batch: list[dict[str, Any]],
    *,
    config: TrainingConfig,
    device: torch.device,
    df_ratio: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the isolated M1518 training objective."""
    queries = [row['query'] for row in batch]
    positives = [row['pos'] for row in batch]
    negatives = [negative for row in batch for negative in row['negs']]
    query_tokens = tokenize(
        tokenizer,
        queries,
        max_length=config.max_length,
        device=device,
    )
    document_tokens = tokenize(
        tokenizer,
        positives + negatives,
        max_length=config.max_length,
        device=device,
    )
    query_representation = model(
        query_tokens['input_ids'],
        query_tokens['attention_mask'],
    ).float()
    document_representation = model(
        document_tokens['input_ids'],
        document_tokens['attention_mask'],
    ).float()
    student = compute_student_scores(
        query_representation,
        document_representation,
        len(batch),
        config.n_negs,
    )
    teacher = torch.tensor(
        [
            [row['pos_score']] + row['neg_scores']
            for row in batch
        ],
        dtype=student.dtype,
        device=device,
    )
    kl_loss = kl_distillation_loss(
        student,
        teacher,
        config.temperature,
    )
    query_flops = flops_loss(query_representation)
    df_weights_active = config.mode == 'df-flops' and df_ratio is not None
    if df_weights_active:
        document_flops = df_flops_loss(
            document_representation,
            df_ratio,
            alpha=config.alpha,
            beta=config.beta,
        )
    else:
        document_flops = flops_loss(document_representation)
    document_flops_scaled = document_flops * (
        config.df_loss_scale if df_weights_active else 1.0
    )
    total = (
        kl_loss
        + config.lambda_q * query_flops
        + config.lambda_d * document_flops_scaled
    )
    diagnostics = {
        'loss': float(total.detach().item()),
        'kl': float(kl_loss.detach().item()),
        'flops_q': float(query_flops.detach().item()),
        'flops_d': float(document_flops.detach().item()),
        'flops_d_scaled': float(document_flops_scaled.detach().item()),
        'df_loss_scale_active': (
            config.df_loss_scale if df_weights_active else 1.0
        ),
        'pair_accuracy': pair_accuracy(student.detach()),
        'nnz_q_mean': float(
            (query_representation.detach() > 0).sum(-1).float().mean().item()
        ),
        'nnz_d_mean': float(
            (document_representation.detach() > 0)
            .sum(-1)
            .float()
            .mean()
            .item()
        ),
    }
    return total, diagnostics


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    config: TrainingConfig,
    device: torch.device,
    reference_scores: torch.Tensor | None,
) -> tuple[dict[str, Any], torch.Tensor, DocumentFrequencyEstimator]:
    """Measure ranking plus real TopK DF/touch on a fixed sample."""
    model.eval()
    all_student = []
    all_teacher = []
    query_dimensions: list[list[int]] = []
    document_dimensions: list[list[int]] = []
    estimator: DocumentFrequencyEstimator | None = None
    document_active_total = 0
    query_active_total = 0
    document_rows = 0
    query_rows = 0

    for batch in batched(rows, config.eval_batch_size):
        queries = [row['query'] for row in batch]
        positives = [row['pos'] for row in batch]
        negatives = [negative for row in batch for negative in row['negs']]
        query_tokens = tokenize(
            tokenizer,
            queries,
            max_length=config.max_length,
            device=device,
        )
        document_tokens = tokenize(
            tokenizer,
            positives + negatives,
            max_length=config.max_length,
            device=device,
        )
        query_full = model(
            query_tokens['input_ids'],
            query_tokens['attention_mask'],
        ).float()
        document_full = model(
            document_tokens['input_ids'],
            document_tokens['attention_mask'],
        ).float()
        query = top_k_prune(query_full, config.query_k)
        document = top_k_prune(document_full, config.document_k)
        student = compute_student_scores(
            query,
            document,
            len(batch),
            config.n_negs,
        )
        teacher = torch.tensor(
            [
                [row['pos_score']] + row['neg_scores']
                for row in batch
            ],
            dtype=student.dtype,
            device=device,
        )
        all_student.append(student.cpu())
        all_teacher.append(teacher.cpu())

        if estimator is None:
            estimator = DocumentFrequencyEstimator(
                width=document.shape[1],
                alpha=config.alpha,
                beta=config.beta,
            )
        estimator.update(document.cpu())
        query_top = torch.topk(
            query,
            config.query_k,
            dim=-1,
        )
        document_top = torch.topk(
            document,
            config.document_k,
            dim=-1,
        )
        query_dimensions.extend(
            _positive_topk_dimensions(query_top.values, query_top.indices)
        )
        document_dimensions.extend(
            _positive_topk_dimensions(
                document_top.values,
                document_top.indices,
            )
        )
        query_active_total += int((query > 0).sum().item())
        document_active_total += int((document > 0).sum().item())
        query_rows += query.shape[0]
        document_rows += document.shape[0]

    if estimator is None:
        raise RuntimeError('evaluation sample is empty')
    student_scores = torch.cat(all_student)
    teacher_scores = torch.cat(all_teacher)
    df_ratio = estimator.df_ratio()
    active_counts = estimator.active_counts.numpy()
    total_postings = int(active_counts.sum())
    active = active_counts[active_counts > 0]
    head_size = max(1, math.ceil(len(active) * 0.01))
    head_share = (
        float(np.sort(active)[-head_size:].sum() / total_postings)
        if total_postings
        else 0.0
    )
    touch_mean, touch_p95 = touched_document_ratio(
        query_dimensions,
        document_dimensions,
    )
    metrics: dict[str, Any] = {
        'rows': len(rows),
        'kl': float(
            kl_distillation_loss(
                student_scores,
                teacher_scores,
                config.temperature,
            ).item()
        ),
        'pair_accuracy': pair_accuracy(student_scores),
        'top1_accuracy': float(
            (student_scores.argmax(-1) == 0).float().mean().item()
        ),
        'top_atom_df_ratio': float(df_ratio.max().item()),
        'head_1pct_posting_share': head_share,
        'mean_query_active': query_active_total / max(query_rows, 1),
        'mean_document_active': (
            document_active_total / max(document_rows, 1)
        ),
        'touched_document_ratio_mean': touch_mean,
        'touched_document_ratio_p95': touch_p95,
    }
    if reference_scores is not None:
        metrics['score_cosine_to_initial'] = score_cosine(
            student_scores,
            reference_scores,
        )
        metrics['top1_agreement_to_initial'] = float(
            (
                student_scores.argmax(-1)
                == reference_scores.argmax(-1)
            )
            .float()
            .mean()
            .item()
        )
    return metrics, student_scores, estimator


def batched(rows: Sequence[Any], size: int) -> Iterator[list[Any]]:
    for start in range(0, len(rows), size):
        yield list(rows[start : start + size])


def _positive_topk_dimensions(
    values: torch.Tensor,
    indices: torch.Tensor,
) -> list[list[int]]:
    result = []
    for row_values, row_indices in zip(values, indices, strict=True):
        result.append(row_indices[row_values > 0].cpu().tolist())
    return result


class MetricsLogger:
    def __init__(self, path: Path, clearml_task: Any = None) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clearml_task = clearml_task

    def write(self, row: dict[str, Any]) -> None:
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
        print(json.dumps(row, sort_keys=True), flush=True)
        if self.clearml_task is None:
            return
        logger = self.clearml_task.get_logger()
        iteration = int(row.get('optimizer_step', 0))
        for name, value in row.items():
            if isinstance(value, (int, float)) and name != 'optimizer_step':
                logger.report_scalar(
                    title=str(row.get('kind', 'metrics')),
                    series=name,
                    value=float(value),
                    iteration=iteration,
                )


def initialize_clearml(args: argparse.Namespace, config: TrainingConfig) -> Any:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task
    except ImportError:
        print('ClearML unavailable; continuing with local JSONL', flush=True)
        return None
    task = Task.init(
        project_name=args.clearml_project,
        task_name=args.clearml_task or f'm1518-s1-{config.mode}',
        reuse_last_task_id=False,
    )
    task.connect(asdict(config), name='training')
    return task


def save_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any,
    output_dir: Path,
    *,
    step: int,
    estimator: DocumentFrequencyEstimator | None,
    config: TrainingConfig,
) -> None:
    checkpoint = output_dir / f'checkpoint-{step:04d}'
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.llm.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    state = {
        'optimizer_step': step,
        'config': asdict(config),
        'df_estimator': estimator.state_dict() if estimator else None,
    }
    torch.save(state, checkpoint / 'm1518_state.pt')


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        mode=args.mode,
        seed=args.seed,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        n_negs=args.n_negs,
        temperature=args.temperature,
        lambda_q=args.lambda_q,
        lambda_d=args.lambda_d,
        df_loss_scale=args.df_loss_scale,
        eval_every=args.eval_every,
        eval_samples=args.eval_samples,
        eval_batch_size=args.eval_batch_size,
        query_k=args.query_k,
        document_k=args.document_k,
        alpha=args.alpha,
        beta=args.beta,
    )
    validate_config(config)
    seed_everything(config.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'config.json').write_text(
        json.dumps(asdict(config), indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )

    sys.path.insert(0, str(args.external_src.resolve()))
    from load_sae import load_sae
    from splare import SPLARE

    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError('M1518-S1 requires CUDA')
    device = torch.device('cuda')
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_path)
    base = AutoModel.from_pretrained(
        args.backbone,
        torch_dtype=torch.bfloat16,
        attn_implementation='eager',
    )
    patched = disable_causal_mask(base)
    base.config.use_cache = False
    llm = PeftModel.from_pretrained(
        base,
        args.adapter_path,
        is_trainable=True,
    )
    if hasattr(llm, 'gradient_checkpointing_enable'):
        llm.gradient_checkpointing_enable()
    if hasattr(llm, 'enable_input_require_grads'):
        llm.enable_input_require_grads()
    weights, bias, threshold = load_sae(
        args.sae_repo,
        args.sae_layer,
        args.sae_width,
        args.sae_l0,
    )
    model = SPLARE(
        llm,
        weights.to(device),
        bias.to(device),
        layer_l=args.sae_layer,
        sae_threshold=threshold.to(device),
    ).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError('adapter has no trainable parameters')
    print(
        f'bidirectional_modules={patched} trainable_parameters='
        f'{sum(parameter.numel() for parameter in trainable)}',
        flush=True,
    )

    training = TeacherDataset(args.train_data, config.n_negs)
    validation = TeacherDataset(args.validation_data, config.n_negs)
    eval_rows = validation.rows[: config.eval_samples]
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        training,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=lambda rows: rows,
        generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)
    clearml_task = initialize_clearml(args, config)
    logger = MetricsLogger(args.output_dir / 'metrics.jsonl', clearml_task)

    initial_metrics, initial_scores, initial_estimator = evaluate(
        model,
        tokenizer,
        eval_rows,
        config=config,
        device=device,
        reference_scores=None,
    )
    logger.write(
        {'kind': 'evaluation', 'optimizer_step': 0, **initial_metrics}
    )
    active_estimator: DocumentFrequencyEstimator | None = None
    optimizer.zero_grad(set_to_none=True)
    optimizer_step = 0
    micro_step = 0
    epoch = 0
    start_time = time.monotonic()

    while optimizer_step < config.max_steps:
        model.train()
        for batch in loader:
            df_ratio = (
                active_estimator.df_ratio()
                if active_estimator is not None
                else None
            )
            total, diagnostics = forward_training_batch(
                model,
                tokenizer,
                batch,
                config=config,
                device=device,
                df_ratio=df_ratio,
            )
            (total / config.grad_accum).backward()
            micro_step += 1
            if micro_step % config.grad_accum:
                continue
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            logger.write(
                {
                    'kind': 'training',
                    'optimizer_step': optimizer_step,
                    'epoch': epoch,
                    'elapsed_seconds': time.monotonic() - start_time,
                    'df_weights_active': active_estimator is not None,
                    **diagnostics,
                }
            )

            should_evaluate = (
                optimizer_step % config.eval_every == 0
                or optimizer_step == config.max_steps
            )
            if should_evaluate:
                metrics, _, measured_estimator = evaluate(
                    model,
                    tokenizer,
                    eval_rows,
                    config=config,
                    device=device,
                    reference_scores=initial_scores,
                )
                logger.write(
                    {
                        'kind': 'evaluation',
                        'optimizer_step': optimizer_step,
                        **metrics,
                    }
                )
                if config.mode == 'df-flops':
                    active_estimator = measured_estimator
                save_checkpoint(
                    model,
                    tokenizer,
                    args.output_dir,
                    step=optimizer_step,
                    estimator=active_estimator,
                    config=config,
                )
                model.train()
            if optimizer_step >= config.max_steps:
                break
        epoch += 1

    summary = {
        'schema_version': 1,
        'experiment': 'M1518-S1',
        'mode': config.mode,
        'config': asdict(config),
        'training_rows': len(training),
        'validation_rows': len(validation),
        'initial_df_estimator': initial_estimator.state_dict(),
        'elapsed_seconds': time.monotonic() - start_time,
        'completed_optimizer_steps': optimizer_step,
    }
    torch.save(summary, args.output_dir / 'summary.pt')
    json_summary = dict(summary)
    json_summary.pop('initial_df_estimator')
    (args.output_dir / 'summary.json').write_text(
        json.dumps(json_summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    if clearml_task is not None:
        clearml_task.close()


def validate_config(config: TrainingConfig) -> None:
    if config.max_steps <= 0:
        raise ValueError('max_steps must be positive')
    if config.batch_size <= 0 or config.grad_accum <= 0:
        raise ValueError('batch_size and grad_accum must be positive')
    if config.eval_every <= 0 or config.eval_samples <= 0:
        raise ValueError('evaluation settings must be positive')
    if config.eval_batch_size <= 0:
        raise ValueError('eval_batch_size must be positive')
    if config.query_k <= 0 or config.document_k <= 0:
        raise ValueError('TopK budgets must be positive')
    if config.df_loss_scale <= 0.0:
        raise ValueError('df_loss_scale must be positive')


def seed_everything(seed: int) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


if __name__ == '__main__':
    main()
