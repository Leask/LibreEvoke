#!/usr/bin/env python3
"""Run the fixed 500-step M1680 vocabulary adaptation canary."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from audit_m1680_vocabulary_transfer import activation_profile


SCHEMA = 'm1680_vocabulary_adaptation_v1'
EVAL_STEPS = (0, 100, 250, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--source-tokenizer', type=Path, required=True)
    parser.add_argument('--data', type=Path, nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--gradient-accumulation', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--mlm-probability', type=float, default=0.30)
    parser.add_argument('--new-token-mask-weight', type=float, default=2.0)
    parser.add_argument('--validation-texts', type=int, default=64)
    parser.add_argument('--activation-texts', type=int, default=64)
    parser.add_argument('--min-text-characters', type=int, default=64)
    parser.add_argument('--apc-shift', type=float, default=5.0)
    parser.add_argument('--seed', type=int, default=1681)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1680')
    parser.add_argument(
        '--clearml-task',
        default='m1680-s2-500-step-vocabulary-adaptation',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1680-s2] {message}', flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task

        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task,
            reuse_last_task_id=False,
        )
        parameters = {
            key: [str(item) for item in value]
            if isinstance(value, list) and value and isinstance(value[0], Path)
            else str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        task.connect(parameters)
        return task
    except Exception as exc:  # pragma: no cover - optional service.
        log(f'ClearML unavailable: {exc}')
        return None


def load_wikitext(
    paths: Sequence[Path],
    *,
    required: int,
    minimum_characters: int,
    seed: int,
) -> list[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        'parquet',
        data_files=[str(path) for path in paths],
        split='train',
    ).shuffle(seed=seed)
    texts: list[str] = []
    for row in dataset:
        text = str(row['text']).strip()
        if len(text) < minimum_characters:
            continue
        texts.append(text)
        if len(texts) >= required:
            break
    if len(texts) < required:
        raise RuntimeError(f'only loaded {len(texts)} usable texts')
    return texts


def new_token_mask(source_tokenizer: Any, tokenizer: Any) -> torch.Tensor:
    source_vocabulary = source_tokenizer.get_vocab()
    target_vocabulary = tokenizer.get_vocab()
    mask = torch.zeros(len(tokenizer), dtype=torch.bool)
    for token, token_id in target_vocabulary.items():
        if token not in source_vocabulary:
            mask[token_id] = True
    return mask


def mask_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    tokenizer: Any,
    new_tokens: torch.Tensor,
    probability: float,
    new_token_weight: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = input_ids.device
    special = torch.zeros(len(tokenizer), dtype=torch.bool, device=device)
    special[tokenizer.all_special_ids] = True
    eligible = attention_mask.bool() & ~special[input_ids]
    weights = torch.ones_like(input_ids, dtype=torch.float32)
    weights[new_tokens.to(device)[input_ids]] = new_token_weight
    weights *= eligible
    eligible_count = eligible.sum(dim=1, keepdim=True).clamp_min(1)
    normalizer = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    probabilities = probability * eligible_count * weights / normalizer
    probabilities = probabilities.clamp_max(1.0)
    masked = torch.rand(
        input_ids.shape,
        device=device,
        generator=generator,
    ) < probabilities
    masked &= eligible

    labels = input_ids.clone()
    labels[~masked] = -100
    replaced = input_ids.clone()
    decisions = torch.rand(
        input_ids.shape,
        device=device,
        generator=generator,
    )
    replace_mask = masked & (decisions < 0.80)
    replaced[replace_mask] = tokenizer.mask_token_id
    random_mask = masked & (decisions >= 0.80) & (decisions < 0.90)
    random_tokens = torch.randint(
        len(tokenizer),
        input_ids.shape,
        device=device,
        generator=generator,
    )
    replaced[random_mask] = random_tokens[random_mask]
    return replaced, labels


def model_inputs(model: Any, encoded: dict[str, torch.Tensor]) -> dict[str, Any]:
    accepted = set(inspect.signature(model.forward).parameters)
    return {key: value for key, value in encoded.items() if key in accepted}


def encode_and_mask(
    texts: Sequence[str],
    *,
    model: Any,
    tokenizer: Any,
    new_tokens: torch.Tensor,
    device: torch.device,
    max_length: int,
    probability: float,
    new_token_weight: float,
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        padding='max_length',
        truncation=True,
        max_length=max_length,
        return_tensors='pt',
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    masked, labels = mask_tokens(
        encoded['input_ids'],
        encoded['attention_mask'],
        tokenizer=tokenizer,
        new_tokens=new_tokens,
        probability=probability,
        new_token_weight=new_token_weight,
        generator=generator,
    )
    encoded['input_ids'] = masked
    return model_inputs(model, encoded), labels


@torch.no_grad()
def evaluate_mlm(
    model: Any,
    batches: Sequence[tuple[dict[str, torch.Tensor], torch.Tensor]],
    new_tokens: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    losses: list[torch.Tensor] = []
    new_losses: list[torch.Tensor] = []
    overlap_losses: list[torch.Tensor] = []
    new_masked = 0
    overlap_masked = 0
    for encoded, labels in batches:
        context = (
            torch.autocast(device_type='cuda', dtype=torch.bfloat16)
            if device.type == 'cuda'
            else torch.autocast(device_type='cpu', enabled=False)
        )
        with context:
            logits = model(**encoded).logits.float()
        token_losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction='none',
            ignore_index=-100,
        ).reshape_as(labels)
        valid = labels != -100
        is_new = valid & new_tokens.to(device)[labels.clamp_min(0)]
        is_overlap = valid & ~is_new
        losses.append(token_losses[valid].cpu())
        if is_new.any():
            new_losses.append(token_losses[is_new].cpu())
        if is_overlap.any():
            overlap_losses.append(token_losses[is_overlap].cpu())
        new_masked += int(is_new.sum().item())
        overlap_masked += int(is_overlap.sum().item())
    return {
        'loss': float(torch.cat(losses).mean().item()),
        'new_token_loss': float(torch.cat(new_losses).mean().item()),
        'overlap_token_loss': float(torch.cat(overlap_losses).mean().item()),
        'new_masked_tokens': new_masked,
        'overlap_masked_tokens': overlap_masked,
    }


def embedding_drift(
    initial: torch.Tensor,
    current: torch.Tensor,
    *,
    new_tokens: torch.Tensor,
) -> dict[str, float]:
    initial = initial.float()
    current = current.detach().float().cpu()
    cosine = F.cosine_similarity(initial, current, dim=1)
    return {
        'all_cosine_mean': float(cosine.mean().item()),
        'new_cosine_mean': float(cosine[new_tokens].mean().item()),
        'overlap_cosine_mean': float(cosine[~new_tokens].mean().item()),
    }


def adaptation_gate(payload: dict[str, Any]) -> dict[str, Any]:
    initial = payload['evaluations']['0']['mlm']
    final = payload['evaluations'][str(payload['config']['steps'])]
    final_mlm = final['mlm']
    apc = final['activation_apc_c5']
    drift = final['embedding_drift']
    checks = {
        'overall_mlm_improves': (
            final_mlm['loss'] <= initial['loss'] * 0.95
        ),
        'new_token_mlm_improves': (
            final_mlm['new_token_loss']
            <= initial['new_token_loss'] * 0.95
        ),
        'overlap_geometry_preserved': (
            drift['overlap_cosine_mean'] >= 0.95
        ),
        'new_geometry_preserved': drift['new_cosine_mean'] >= 0.90,
        'post_mlm_apc_plateau': (
            0.30 <= apc['token_activation_rate'] <= 0.50
        ),
        'post_mlm_apc_long_tail': (
            apc['positive_logit_p99_p50'] >= 2.0
        ),
        'post_mlm_apc_finite': apc['finite'],
    }
    return {
        'checks': checks,
        'authorize_retrieval_canary': all(checks.values()),
    }


def markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M1680 500-Step Vocabulary Adaptation',
        '',
        f"Decision: **{'PASS' if payload['gate']['authorize_retrieval_canary'] else 'STOP'}**",
        '',
        '| Step | MLM | New-token MLM | Overlap MLM |',
        '| ---: | ---: | ---: | ---: |',
    ]
    for step, evaluation in payload['evaluations'].items():
        mlm = evaluation['mlm']
        lines.append(
            f"| {step} | {mlm['loss']:.6f} | "
            f"{mlm['new_token_loss']:.6f} | "
            f"{mlm['overlap_token_loss']:.6f} |"
        )
    final = payload['evaluations'][str(payload['config']['steps'])]
    lines.extend([
        '',
        '## Final Shape',
        '',
        f"- Unshifted activation: `{final['activation_pre_apc']['token_activation_rate']:.6f}`",
        f"- Fixed c=5 activation: `{final['activation_apc_c5']['token_activation_rate']:.6f}`",
        f"- New/overlap cosine: `{final['embedding_drift']['new_cosine_mean']:.6f}` / "
        f"`{final['embedding_drift']['overlap_cosine_mean']:.6f}`",
        '',
        '## Gate',
        '',
    ])
    for name, passed in payload['gate']['checks'].items():
        lines.append(f"- `{name}`: `{'pass' if passed else 'fail'}`")
    lines.extend([
        '',
        'A pass authorizes only a paired standard retrieval-distillation canary.',
        'It is not a retrieval or product promotion result.',
        '',
    ])
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    task = init_clearml(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
    )
    source_tokenizer = AutoTokenizer.from_pretrained(
        args.source_tokenizer,
        local_files_only=True,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.float32,
    ).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    embedding = model.get_input_embeddings().weight
    bias = model.get_output_embeddings().bias
    embedding.requires_grad_(True)
    bias.requires_grad_(True)
    initial_embedding = embedding.detach().float().cpu().clone()
    new_tokens = new_token_mask(source_tokenizer, tokenizer)
    log(
        f'trainable parameters={embedding.numel() + bias.numel():,}; '
        f'new tokens={int(new_tokens.sum()):,}'
    )

    required = (
        args.steps * args.batch_size * args.gradient_accumulation
        + args.validation_texts
    )
    texts = load_wikitext(
        args.data,
        required=required,
        minimum_characters=args.min_text_characters,
        seed=args.seed,
    )
    validation = texts[:args.validation_texts]
    training = texts[args.validation_texts:]
    eval_generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    eval_batches = []
    for start in range(0, len(validation), args.batch_size):
        eval_batches.append(
            encode_and_mask(
                validation[start:start + args.batch_size],
                model=model,
                tokenizer=tokenizer,
                new_tokens=new_tokens,
                device=device,
                max_length=args.max_length,
                probability=args.mlm_probability,
                new_token_weight=args.new_token_mask_weight,
                generator=eval_generator,
            )
        )

    optimizer = torch.optim.AdamW(
        [embedding, bias],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    def learning_rate_factor(step: int) -> float:
        if step < args.warmup_steps:
            return max(step, 1) / max(args.warmup_steps, 1)
        progress = (
            (step - args.warmup_steps)
            / max(args.steps - args.warmup_steps, 1)
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        learning_rate_factor,
    )
    train_generator = torch.Generator(device=device).manual_seed(args.seed + 2)
    evaluations: dict[str, Any] = {}

    def evaluate(step: int, include_shape: bool) -> None:
        current: dict[str, Any] = {
            'mlm': evaluate_mlm(model, eval_batches, new_tokens, device),
            'embedding_drift': embedding_drift(
                initial_embedding,
                embedding,
                new_tokens=new_tokens,
            ),
        }
        if include_shape:
            activation_texts = validation[:args.activation_texts]
            current['activation_pre_apc'] = activation_profile(
                model,
                tokenizer,
                activation_texts,
                device=device,
                max_length=args.max_length,
                batch_size=max(1, args.batch_size // 4),
            )
            with torch.no_grad():
                bias.sub_(args.apc_shift)
            current['activation_apc_c5'] = activation_profile(
                model,
                tokenizer,
                activation_texts,
                device=device,
                max_length=args.max_length,
                batch_size=max(1, args.batch_size // 4),
            )
            with torch.no_grad():
                bias.add_(args.apc_shift)
        evaluations[str(step)] = current
        mlm = current['mlm']
        log(
            f"step={step} mlm={mlm['loss']:.6f} "
            f"new={mlm['new_token_loss']:.6f}"
        )
        if task is not None:
            logger = task.get_logger()
            for name in ('loss', 'new_token_loss', 'overlap_token_loss'):
                logger.report_scalar('heldout_mlm', name, mlm[name], step)

    evaluate(0, include_shape=True)
    model.train()
    cursor = 0
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        step_loss = 0.0
        for _ in range(args.gradient_accumulation):
            batch = training[cursor:cursor + args.batch_size]
            cursor += args.batch_size
            encoded, labels = encode_and_mask(
                batch,
                model=model,
                tokenizer=tokenizer,
                new_tokens=new_tokens,
                device=device,
                max_length=args.max_length,
                probability=args.mlm_probability,
                new_token_weight=args.new_token_mask_weight,
                generator=train_generator,
            )
            context = (
                torch.autocast(device_type='cuda', dtype=torch.bfloat16)
                if device.type == 'cuda'
                else torch.autocast(device_type='cpu', enabled=False)
            )
            with context:
                loss = model(**encoded, labels=labels).loss
                loss = loss / args.gradient_accumulation
            loss.backward()
            step_loss += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_([embedding, bias], args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if task is not None:
            task.get_logger().report_scalar(
                'train',
                'loss',
                step_loss,
                step,
            )
        if step in EVAL_STEPS or step == args.steps:
            evaluate(step, include_shape=step == args.steps)
            model.train()

    unshifted_dir = args.output_dir / 'mlm_model'
    model.save_pretrained(unshifted_dir, safe_serialization=True)
    tokenizer.save_pretrained(unshifted_dir)
    with torch.no_grad():
        bias.sub_(args.apc_shift)
    apc_dir = args.output_dir / 'mlm_apc_c5_model'
    model.save_pretrained(apc_dir, safe_serialization=True)
    tokenizer.save_pretrained(apc_dir)

    payload = {
        'schema': SCHEMA,
        'config': {
            'model_path': str(args.model_path),
            'source_tokenizer': str(args.source_tokenizer),
            'data': [str(path) for path in args.data],
            'steps': args.steps,
            'batch_size': args.batch_size,
            'gradient_accumulation': args.gradient_accumulation,
            'effective_batch_size': (
                args.batch_size * args.gradient_accumulation
            ),
            'learning_rate': args.learning_rate,
            'warmup_steps': args.warmup_steps,
            'max_length': args.max_length,
            'mlm_probability': args.mlm_probability,
            'new_token_mask_weight': args.new_token_mask_weight,
            'apc_shift': args.apc_shift,
            'seed': args.seed,
        },
        'trainable_parameters': embedding.numel() + bias.numel(),
        'new_token_count': int(new_tokens.sum().item()),
        'evaluations': evaluations,
        'artifacts': {
            'mlm_model': str(unshifted_dir),
            'mlm_apc_c5_model': str(apc_dir),
        },
    }
    payload['gate'] = adaptation_gate(payload)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        markdown(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('m1680_s2_summary', payload)
        task.close()
    log(
        'decision='
        f"{'authorize_retrieval' if payload['gate']['authorize_retrieval_canary'] else 'stop'}"
    )


if __name__ == '__main__':
    main()
