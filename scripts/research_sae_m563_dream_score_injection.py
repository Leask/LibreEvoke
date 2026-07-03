#!/usr/bin/env python3
"""M563 true DREAM-style score injection canary.

M561 used frozen-LM target likelihood as an external teacher distribution.
M563 instead injects posting-encoder candidate weights into selected frozen-LM
attention heads, then backpropagates target-token cross entropy through those
weights into the posting encoder.  The language model remains frozen.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    load_qrels,
    top_indices,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    evaluate_posting_source as evaluate_posting_source_with_rankings,
    parse_csv,
    split_queries,
)
from research_sae_m551_dream_lite_posting import (
    DreamLitePostingEncoder,
    dense_active_recall,
    dense_kl_loss,
    dense_pairwise_order_loss,
    dense_support_loss,
    dense_top1_competition_loss,
    mean,
    round_list,
    safe_normalize,
    sample_candidate_negatives,
    sample_rows,
    summarize_sources,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m563-dream-score-injection')
DEFAULT_TASKS = 'FiQA2018,SCIDOCS,TRECCOVID'
DEFAULT_HEADS = '4:1,4:0,3:7,3:1,4:2'

_INJECTION_CONTEXT: 'InjectionContext | None' = None
_ORIGINAL_EAGER_ATTENTION: Any | None = None
_ORIGINAL_QWEN2_EAGER_ATTENTION: Any | None = None


@dataclass(frozen=True)
class InjectionPrompt:
    input_ids: torch.Tensor
    doc_spans: list[tuple[int, int]]
    query_span: tuple[int, int]
    target_span: tuple[int, int]


@dataclass(frozen=True)
class InjectionContext:
    candidate_weights: torch.Tensor
    doc_spans: list[tuple[int, int]]
    query_span: tuple[int, int]
    selected_heads: dict[int, set[int]]
    gate: float


@dataclass(frozen=True)
class TrainingExample:
    candidate_indices: np.ndarray
    prompt: InjectionPrompt
    query_index: int
    target_scores: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M563 DREAM score-injection canary.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--lm-model', default='distilgpt2')
    parser.add_argument('--lm-cache-dir', type=Path, default=None)
    parser.add_argument('--selected-heads', default=DEFAULT_HEADS)
    parser.add_argument('--teacher-pool-k', type=int, default=8)
    parser.add_argument('--random-negatives', type=int, default=8)
    parser.add_argument('--max-train-groups', type=int, default=32)
    parser.add_argument('--train-query-fraction', type=float, default=0.6)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--max-doc-tokens', type=int, default=48)
    parser.add_argument('--max-query-tokens', type=int, default=32)
    parser.add_argument('--max-target-tokens', type=int, default=64)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--variant', default='shared_locked_support_residual')
    parser.add_argument('--hidden-dims', type=int, default=768)
    parser.add_argument('--residual-scale', type=float, default=0.0125)
    parser.add_argument('--coordinate-gain-clip', type=float, default=0.0)
    parser.add_argument('--learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--injection-gate', type=float, default=0.35)
    parser.add_argument('--injection-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.025)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--lm-loss-weight', type=float, default=1.0)
    parser.add_argument('--anchor-listwise-weight', type=float, default=0.25)
    parser.add_argument('--top1-weight', type=float, default=0.0)
    parser.add_argument('--pairwise-weight', type=float, default=0.0)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=10.0)
    parser.add_argument('--support-weight', type=float, default=0.5)
    parser.add_argument('--min-active-recall', type=float, default=0.995)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=563)
    parser.add_argument('--json-name', default='m563_dream_score_injection.json')
    parser.add_argument('--report-name', default='m563_dream_score_injection.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m563] {message}', flush=True)


def parse_selected_heads(raw: str) -> dict[int, set[int]]:
    heads: dict[int, set[int]] = {}
    for item in parse_csv(raw):
        if ':' not in item:
            raise ValueError(f'invalid selected head: {item}')
        layer_raw, head_raw = item.split(':', 1)
        heads.setdefault(int(layer_raw), set()).add(int(head_raw))
    return heads


def install_attention_patch(lm_model: str) -> None:
    model_name = lm_model.lower()
    if 'qwen' in model_name:
        install_qwen2_attention_patch()
        return
    install_gpt2_attention_patch()


def install_gpt2_attention_patch() -> None:
    from transformers.models.gpt2 import modeling_gpt2

    global _ORIGINAL_EAGER_ATTENTION
    if _ORIGINAL_EAGER_ATTENTION is None:
        _ORIGINAL_EAGER_ATTENTION = modeling_gpt2.eager_attention_forward
        modeling_gpt2.eager_attention_forward = patched_eager_attention_forward


def install_qwen2_attention_patch() -> None:
    from transformers.models.qwen2 import modeling_qwen2

    global _ORIGINAL_QWEN2_EAGER_ATTENTION
    if _ORIGINAL_QWEN2_EAGER_ATTENTION is None:
        _ORIGINAL_QWEN2_EAGER_ATTENTION = modeling_qwen2.eager_attention_forward
        modeling_qwen2.eager_attention_forward = patched_qwen2_attention_forward


def patched_eager_attention_forward(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    head_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _INJECTION_CONTEXT is None:
        return _ORIGINAL_EAGER_ATTENTION(
            module,
            query,
            key,
            value,
            attention_mask,
            head_mask=head_mask,
            **kwargs,
        )
    attn_weights = torch.matmul(query, key.transpose(-1, -2))
    if module.scale_attn_weights:
        scale = torch.full(
            [],
            value.size(-1) ** 0.5,
            dtype=attn_weights.dtype,
            device=attn_weights.device,
        )
        attn_weights = attn_weights / scale
    if module.scale_attn_by_inverse_layer_idx:
        attn_weights = attn_weights / float(module.layer_idx + 1)
    if not module.is_cross_attention:
        query_length, key_length = query.size(-2), key.size(-2)
        causal_mask = module.bias[
            :,
            :,
            key_length - query_length:key_length,
            :key_length,
        ]
        mask_value = torch.full(
            [],
            torch.finfo(attn_weights.dtype).min,
            dtype=attn_weights.dtype,
            device=attn_weights.device,
        )
        attn_weights = torch.where(causal_mask, attn_weights, mask_value)
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        attn_weights = attn_weights + causal_mask
    attn_weights = F.softmax(attn_weights, dim=-1)
    attn_weights = apply_score_guidance(
        module=module,
        attn_weights=attn_weights,
        context=_INJECTION_CONTEXT,
    )
    attn_weights = attn_weights.type(value.dtype)
    attn_weights = module.attn_dropout(attn_weights)
    if head_mask is not None:
        attn_weights = attn_weights * head_mask
    attn_output = torch.matmul(attn_weights, value)
    return attn_output.transpose(1, 2), attn_weights


def patched_qwen2_attention_forward(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _INJECTION_CONTEXT is None:
        return _ORIGINAL_QWEN2_EAGER_ATTENTION(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            **kwargs,
        )
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_weights = attn_weights.to(query.dtype)
    attn_weights = apply_score_guidance(
        module=module,
        attn_weights=attn_weights,
        context=_INJECTION_CONTEXT,
    )
    attn_weights = F.dropout(
        attn_weights,
        p=dropout,
        training=module.training,
    )
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def apply_score_guidance(
    *,
    module: Any,
    attn_weights: torch.Tensor,
    context: InjectionContext,
) -> torch.Tensor:
    layer_heads = context.selected_heads.get(int(module.layer_idx), set())
    if not layer_heads:
        return attn_weights
    query_start, query_end = context.query_span
    if query_end <= query_start:
        return attn_weights
    guided_weights = attn_weights.clone()
    candidate_weights = context.candidate_weights.to(
        device=attn_weights.device,
        dtype=attn_weights.dtype,
    )
    gate = min(max(float(context.gate), 0.0), 1.0)
    batch_index = 0
    for head_index in sorted(layer_heads):
        if head_index >= attn_weights.shape[1]:
            continue
        for row_index in range(query_start, query_end):
            original = attn_weights[batch_index, head_index, row_index]
            guided = torch.zeros_like(original)
            for doc_index, (doc_start, doc_end) in enumerate(context.doc_spans):
                if doc_index >= candidate_weights.shape[0] or doc_end <= doc_start:
                    continue
                token_pref = original[doc_start:doc_end].detach()
                denom = torch.clamp(token_pref.sum(), min=1.0e-8)
                guided[doc_start:doc_end] = (
                    candidate_weights[doc_index] * token_pref / denom
                )
            mixed = (1.0 - gate) * original + gate * guided
            mixed = mixed / torch.clamp(mixed.sum(), min=1.0e-8)
            guided_weights[batch_index, head_index, row_index] = mixed
    return guided_weights


def load_lm(args: argparse.Namespace) -> tuple[Any, Any, torch.device]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict[str, Any] = {}
    if args.lm_cache_dir is not None:
        kwargs['cache_dir'] = str(args.lm_cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.lm_model, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.lm_model,
        attn_implementation='eager',
        **kwargs,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    install_attention_patch(args.lm_model)
    return tokenizer, model, device


def encode_limited(
    tokenizer: Any,
    text: str,
    *,
    max_tokens: int,
) -> list[int]:
    return tokenizer.encode(
        str(text).replace('\n', ' '),
        add_special_tokens=False,
        truncation=max_tokens > 0,
        max_length=None if max_tokens <= 0 else max_tokens,
    )


def build_prompt(
    *,
    tokenizer: Any,
    doc_texts: Sequence[str],
    query_text: str,
    target_text: str,
    args: argparse.Namespace,
) -> InjectionPrompt:
    tokens: list[int] = []
    doc_spans: list[tuple[int, int]] = []
    for index, doc_text in enumerate(doc_texts):
        prefix_ids = encode_limited(
            tokenizer,
            f'Document {index + 1}: ',
            max_tokens=0,
        )
        doc_ids = encode_limited(
            tokenizer,
            doc_text,
            max_tokens=args.max_doc_tokens,
        )
        newline_ids = encode_limited(tokenizer, '\n', max_tokens=0)
        start = len(tokens) + len(prefix_ids)
        stop = start + len(doc_ids)
        tokens.extend(prefix_ids)
        tokens.extend(doc_ids)
        tokens.extend(newline_ids)
        doc_spans.append((start, stop))
    query_prefix = encode_limited(tokenizer, 'Query: ', max_tokens=0)
    query_ids = encode_limited(
        tokenizer,
        query_text,
        max_tokens=args.max_query_tokens,
    )
    target_prefix = encode_limited(tokenizer, '\nTarget: ', max_tokens=0)
    target_ids = encode_limited(
        tokenizer,
        target_text,
        max_tokens=args.max_target_tokens,
    )
    query_start = len(tokens) + len(query_prefix)
    query_stop = query_start + len(query_ids)
    tokens.extend(query_prefix)
    tokens.extend(query_ids)
    target_start = len(tokens) + len(target_prefix)
    target_stop = target_start + len(target_ids)
    tokens.extend(target_prefix)
    tokens.extend(target_ids)
    if target_stop <= target_start:
        raise ValueError('empty target span')
    return InjectionPrompt(
        input_ids=torch.tensor(tokens, dtype=torch.long)[None, :],
        doc_spans=doc_spans,
        query_span=(query_start, query_stop),
        target_span=(target_start, target_stop),
    )


def collect_training_examples(
    *,
    documents: Any,
    queries: Any,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    train_queries: np.ndarray,
    tokenizer: Any,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> list[TrainingExample]:
    query_indices = train_queries
    if args.max_train_groups > 0 and len(query_indices) > args.max_train_groups:
        query_indices = np.asarray(
            sorted(
                rng.choice(
                    query_indices,
                    size=args.max_train_groups,
                    replace=False,
                ).tolist(),
            ),
            dtype=np.int64,
        )
    negative_args = argparse.Namespace(
        hard_negative_pool_k=0,
        hard_negative_ratio=0.0,
        negative_mode='random',
    )
    examples = []
    for query_index in query_indices.tolist():
        scores = doc_matrix @ query_matrix[int(query_index)]
        positives = top_indices(scores, top_k=args.teacher_pool_k)
        if len(positives) == 0:
            continue
        positive_doc = int(positives[0])
        teacher_set = {int(index) for index in positives.tolist()}
        negatives = sample_candidate_negatives(
            scores=scores,
            doc_count=len(documents.ids),
            excluded=teacher_set,
            count=args.random_negatives,
            args=negative_args,
            rng=rng,
        )
        candidates = np.asarray(positives.tolist() + negatives, dtype=np.int64)
        prompt = build_prompt(
            tokenizer=tokenizer,
            doc_texts=[documents.texts[int(index)] for index in candidates],
            query_text=queries.texts[int(query_index)],
            target_text=documents.texts[positive_doc],
            args=args,
        )
        examples.append(
            TrainingExample(
                candidate_indices=candidates,
                prompt=prompt,
                query_index=int(query_index),
                target_scores=scores[candidates].astype(np.float32, copy=False),
            ),
        )
    if not examples:
        raise ValueError('no training examples collected')
    return examples


def score_example(
    *,
    model: DreamLitePostingEncoder,
    doc_tensor: torch.Tensor,
    query_tensor: torch.Tensor,
    example: TrainingExample,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    query_row = query_tensor[example.query_index:example.query_index + 1]
    doc_rows = doc_tensor[
        torch.tensor(
            example.candidate_indices,
            dtype=torch.long,
            device=doc_tensor.device,
        )
    ][None, :, :]
    scores = model.score_groups(query_row, doc_rows, active_dims=args.active_dims)
    targets = torch.tensor(
        example.target_scores,
        dtype=torch.float32,
        device=doc_tensor.device,
    )[None, :]
    weights = F.softmax(scores[0] / args.injection_temperature, dim=0)
    return scores, targets, weights, query_row, doc_rows


def injected_target_loss(
    *,
    lm_model: Any,
    prompt: InjectionPrompt,
    candidate_weights: torch.Tensor,
    selected_heads: dict[int, set[int]],
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    global _INJECTION_CONTEXT
    input_ids = prompt.input_ids.to(device)
    _INJECTION_CONTEXT = InjectionContext(
        candidate_weights=candidate_weights,
        doc_spans=prompt.doc_spans,
        query_span=prompt.query_span,
        selected_heads=selected_heads,
        gate=args.injection_gate,
    )
    try:
        output = lm_model(input_ids=input_ids, use_cache=False)
    finally:
        _INJECTION_CONTEXT = None
    start, stop = prompt.target_span
    positions = torch.arange(start, stop, dtype=torch.long, device=device)
    positions = positions[positions > 0]
    logits = output.logits[0, positions - 1]
    labels = input_ids[0, positions]
    return F.cross_entropy(logits, labels, reduction='mean')


def example_losses(
    *,
    posting_model: DreamLitePostingEncoder,
    lm_model: Any,
    doc_tensor: torch.Tensor,
    query_tensor: torch.Tensor,
    example: TrainingExample,
    selected_heads: dict[int, set[int]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    scores, targets, weights, query_row, doc_rows = score_example(
        model=posting_model,
        doc_tensor=doc_tensor,
        query_tensor=query_tensor,
        example=example,
        args=args,
    )
    lm_loss = injected_target_loss(
        lm_model=lm_model,
        prompt=example.prompt,
        candidate_weights=weights,
        selected_heads=selected_heads,
        args=args,
        device=device,
    )
    listwise_loss = dense_kl_loss(scores=scores, targets=targets, args=args)
    top1_loss = dense_top1_competition_loss(
        scores=scores,
        targets=targets,
        args=args,
    )
    pairwise_loss = dense_pairwise_order_loss(
        scores=scores,
        targets=targets,
        args=args,
    )
    support_loss = dense_support_loss(
        model=posting_model,
        query_rows=query_row,
        doc_rows=doc_rows,
        active_dims=args.active_dims,
    )
    active_recall = dense_active_recall(
        model=posting_model,
        query_rows=query_row,
        doc_rows=doc_rows,
        active_dims=args.active_dims,
    )
    total = (
        args.lm_loss_weight * lm_loss
        + args.anchor_listwise_weight * listwise_loss
        + args.top1_weight * top1_loss
        + args.pairwise_weight * pairwise_loss
        + args.support_weight * support_loss
    )
    return {
        'active_recall': active_recall,
        'listwise_loss': listwise_loss,
        'lm_loss': lm_loss,
        'pairwise_loss': pairwise_loss,
        'support_loss': support_loss,
        'top1_loss': top1_loss,
        'total_loss': total,
    }


def grad_norm(parameters: Sequence[torch.nn.Parameter]) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        value = float(parameter.grad.detach().norm().cpu())
        total += value * value
    return math.sqrt(total)


def evaluate_training_examples(
    *,
    posting_model: DreamLitePostingEncoder,
    lm_model: Any,
    doc_tensor: torch.Tensor,
    query_tensor: torch.Tensor,
    examples: Sequence[TrainingExample],
    selected_heads: dict[int, set[int]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    was_training = posting_model.training
    posting_model.eval()
    rows: dict[str, list[float]] = {
        'active_recall': [],
        'listwise_loss': [],
        'lm_loss': [],
        'pairwise_loss': [],
        'support_loss': [],
        'top1_loss': [],
        'total_loss': [],
    }
    with torch.no_grad():
        for example in examples:
            losses = example_losses(
                posting_model=posting_model,
                lm_model=lm_model,
                doc_tensor=doc_tensor,
                query_tensor=query_tensor,
                example=example,
                selected_heads=selected_heads,
                args=args,
                device=device,
            )
            for name, value in losses.items():
                rows[name].append(float(value.detach().cpu()))
    if was_training:
        posting_model.train()
    return {name: mean(values) for name, values in rows.items()}


def train_posting_model(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    examples: Sequence[TrainingExample],
    lm_model: Any,
    selected_heads: dict[int, set[int]],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[DreamLitePostingEncoder, dict[str, Any]]:
    torch.manual_seed(args.seed)
    posting_model = DreamLitePostingEncoder(
        input_dims=doc_matrix.shape[1],
        hidden_dims=args.hidden_dims,
        residual_scale=args.residual_scale,
        variant=args.variant,
        active_dims=args.active_dims,
        coordinate_gain_clip=args.coordinate_gain_clip,
    ).to(device)
    optimizer = torch.optim.AdamW(
        posting_model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    doc_tensor = torch.tensor(doc_matrix, dtype=torch.float32, device=device)
    query_tensor = torch.tensor(query_matrix, dtype=torch.float32, device=device)
    rng = np.random.default_rng(args.seed)
    initial_eval = evaluate_training_examples(
        posting_model=posting_model,
        lm_model=lm_model,
        doc_tensor=doc_tensor,
        query_tensor=query_tensor,
        examples=examples,
        selected_heads=selected_heads,
        args=args,
        device=device,
    )
    best_state = copy.deepcopy(posting_model.state_dict())
    best_epoch = 0
    best_loss = initial_eval['total_loss']
    epoch_rows = []
    for epoch in range(args.epochs):
        posting_model.train()
        order = rng.permutation(len(examples)).tolist()
        train_rows: dict[str, list[float]] = {
            'active_recall': [],
            'grad_norm': [],
            'listwise_loss': [],
            'lm_loss': [],
            'pairwise_loss': [],
            'support_loss': [],
            'top1_loss': [],
            'total_loss': [],
        }
        for example_index in order:
            losses = example_losses(
                posting_model=posting_model,
                lm_model=lm_model,
                doc_tensor=doc_tensor,
                query_tensor=query_tensor,
                example=examples[int(example_index)],
                selected_heads=selected_heads,
                args=args,
                device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            losses['total_loss'].backward()
            torch.nn.utils.clip_grad_norm_(posting_model.parameters(), 1.0)
            train_rows['grad_norm'].append(
                grad_norm(list(posting_model.parameters())),
            )
            optimizer.step()
            for name, value in losses.items():
                train_rows[name].append(float(value.detach().cpu()))
        validation = evaluate_training_examples(
            posting_model=posting_model,
            lm_model=lm_model,
            doc_tensor=doc_tensor,
            query_tensor=query_tensor,
            examples=examples,
            selected_heads=selected_heads,
            args=args,
            device=device,
        )
        if (
            validation['active_recall'] >= args.min_active_recall
            and validation['total_loss'] < best_loss
        ):
            best_loss = validation['total_loss']
            best_epoch = epoch + 1
            best_state = copy.deepcopy(posting_model.state_dict())
        epoch_rows.append({
            'epoch': epoch + 1,
            'train': {name: mean(values) for name, values in train_rows.items()},
            'validation': validation,
        })
        log(
            f'epoch={epoch + 1} total={validation["total_loss"]:.5f} '
            f'lm={validation["lm_loss"]:.5f} '
            f'active={validation["active_recall"]:.5f}',
        )
    posting_model.load_state_dict(best_state)
    return posting_model.cpu(), {
        'best_epoch': int(best_epoch),
        'epoch_rows': epoch_rows,
        'example_count': int(len(examples)),
        'initial_validation': initial_eval,
        'selected_heads': args.selected_heads,
    }


def project_matrix(
    model: DreamLitePostingEncoder,
    matrix: np.ndarray,
    *,
    kind: str,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            batch = torch.tensor(
                matrix[start:start + batch_size],
                dtype=torch.float32,
            )
            if kind == 'doc':
                projected = model.project_docs(batch)
            elif kind == 'query':
                projected = model.project_queries(batch)
            else:
                raise ValueError(f'unknown projection kind: {kind}')
            chunks.append(projected.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def evaluate_sparse_posting_source(**kwargs: Any) -> dict[str, Any]:
    sources, _rankings = evaluate_posting_source_with_rankings(**kwargs)
    return sources


def run_task(
    *,
    task_root: Path,
    tokenizer: Any,
    lm_model: Any,
    device: torch.device,
    selected_heads: dict[int, set[int]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_root.name))
    task = task_root.name
    log(f'{task}: load rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    documents = sample_rows(documents, limit=args.doc_limit, rng=rng)
    queries = sample_rows(queries, limit=args.query_limit, rng=rng)
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    eval_ids = {queries.ids[int(index)] for index in eval_queries.tolist()}
    eval_qrels = {
        query_id: rels
        for query_id, rels in qrels.items()
        if query_id in eval_ids
    }
    exact_doc = safe_normalize(documents.matrix.copy())
    exact_query = safe_normalize(queries.matrix.copy())
    examples = collect_training_examples(
        documents=documents,
        queries=queries,
        doc_matrix=exact_doc,
        query_matrix=exact_query,
        train_queries=train_queries,
        tokenizer=tokenizer,
        args=args,
        rng=rng,
    )
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_examples={len(examples)} eval={len(eval_queries)}',
    )
    posting_model, training = train_posting_model(
        doc_matrix=exact_doc,
        query_matrix=exact_query,
        examples=examples,
        lm_model=lm_model,
        selected_heads=selected_heads,
        args=args,
        device=device,
    )
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=exact_doc,
            query_matrix=exact_query,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    sources.update(
        evaluate_sparse_posting_source(
            source=f'dense_topk{args.active_dims}_sparse',
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=exact_doc,
            query_matrix=exact_query,
            doc_postings=exact_doc,
            query_postings=exact_query,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            args=args,
            bm25=None,
            query_texts=queries.texts,
        ),
    )
    batch_size = max(128, args.batch_size * 16)
    doc_postings = project_matrix(
        posting_model,
        exact_doc,
        kind='doc',
        batch_size=batch_size,
    )
    query_postings = project_matrix(
        posting_model,
        exact_query,
        kind='query',
        batch_size=batch_size,
    )
    sources.update(
        evaluate_sparse_posting_source(
            source=f'm563_{args.variant}_dream_injection',
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=exact_doc,
            query_matrix=exact_query,
            doc_postings=doc_postings,
            query_postings=query_postings,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            args=args,
            bm25=None,
            query_texts=queries.texts,
        ),
    )
    return {
        'doc_count': len(documents.ids),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'query_count': len(queries.ids),
        'sources': sources,
        'split': 'heldout_query_canary',
        'task': task,
        'task_root': str(task_root),
        'training': training,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M563 DREAM Score-Injection Canary',
        '',
        'M563 injects posting-encoder candidate weights into selected frozen-LM',
        'attention heads, then trains the posting encoder from target-token',
        'cross entropy.  The LM is frozen.',
        '',
        '## Config',
        '',
        f"- LM model: `{payload['config']['lm_model']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Selected heads: `{payload['config']['selected_heads']}`",
        f"- Max train groups: `{payload['config']['max_train_groups']}`",
        f"- Epochs: `{payload['config']['epochs']}`",
        f"- Injection gate: `{payload['config']['injection_gate']}`",
        f"- LM loss weight: `{payload['config']['lm_loss_weight']}`",
        f"- Anchor listwise weight: "
        f"`{payload['config']['anchor_listwise_weight']}`",
        f"- Top1 weight: `{payload['config']['top1_weight']}`",
        f"- Pairwise weight: `{payload['config']['pairwise_weight']}`",
        f"- Support weight: `{payload['config']['support_weight']}`",
        '',
        '## Macro',
        '',
        '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | Tasks |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['ndcg_at_10']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {row['ndcg_at_10']:.5f} | "
            f"{row['map_at_100']:.5f} | {row['recall_at_100']:.5f} | "
            f"{row['mrr_at_20']:.5f} | "
            f"{row['dense_overlap_at_100']:.5f} | {row['tasks']} |",
        )
    lines.extend([
        '',
        '## Training',
        '',
    ])
    for unit in payload['units']:
        training = unit['training']
        lines.append(f"### `{unit['task']}`")
        lines.append('')
        lines.append(f"- examples: `{training['example_count']}`")
        lines.append(f"- best epoch: `{training['best_epoch']}`")
        lines.append(
            f"- initial validation: `{round_metrics(training['initial_validation'])}`",
        )
        for row in training['epoch_rows']:
            lines.append(
                f"- epoch `{row['epoch']}` train "
                f"`{round_metrics(row['train'])}` validation "
                f"`{round_metrics(row['validation'])}`",
            )
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def round_metrics(row: dict[str, float]) -> dict[str, float]:
    return {key: round(float(value), 6) for key, value in sorted(row.items())}


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    selected_heads = parse_selected_heads(args.selected_heads)
    tokenizer, lm_model, device = load_lm(args)
    tasks = parse_csv(args.tasks)
    units = [
        run_task(
            task_root=args.shared_root / task,
            tokenizer=tokenizer,
            lm_model=lm_model,
            device=device,
            selected_heads=selected_heads,
            args=args,
        )
        for task in tasks
    ]
    payload = {
        'config': {
            'active_dims': int(args.active_dims),
            'anchor_listwise_weight': float(args.anchor_listwise_weight),
            'budget': float(args.budget),
            'coordinate_gain_clip': float(args.coordinate_gain_clip),
            'doc_limit': int(args.doc_limit),
            'epochs': int(args.epochs),
            'hidden_dims': int(args.hidden_dims),
            'injection_gate': float(args.injection_gate),
            'injection_temperature': float(args.injection_temperature),
            'lm_loss_weight': float(args.lm_loss_weight),
            'lm_model': args.lm_model,
            'max_train_groups': int(args.max_train_groups),
            'pairwise_scale': float(args.pairwise_scale),
            'pairwise_weight': float(args.pairwise_weight),
            'pairwise_winners': int(args.pairwise_winners),
            'query_limit': int(args.query_limit),
            'random_negatives': int(args.random_negatives),
            'residual_scale': float(args.residual_scale),
            'seed': int(args.seed),
            'selected_heads': args.selected_heads,
            'support_weight': float(args.support_weight),
            'tasks': tasks,
            'teacher_pool_k': int(args.teacher_pool_k),
            'top1_weight': float(args.top1_weight),
            'variant': args.variant,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'device': str(device),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {'source_macro': summarize_sources(units)},
        'units': units,
    }
    output_root = args.output_root
    write_json(output_root / args.json_name, payload)
    render_markdown(output_root / args.report_name, payload)
    log(f'wrote {output_root / args.json_name}')
    log(f'wrote {output_root / args.report_name}')


if __name__ == '__main__':
    main()
