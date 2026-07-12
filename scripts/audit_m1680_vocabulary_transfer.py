#!/usr/bin/env python3
"""Audit complete vocabulary transfer and sparse activation calibration."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats


SCHEMA = 'm1680_calibrated_vocabulary_transfer_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-model', type=Path, required=True)
    parser.add_argument('--target-model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sample-texts', type=int, default=64)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--semantic-chunk-size', type=int, default=256)
    parser.add_argument('--topology-sample', type=int, default=512)
    parser.add_argument('--topology-k', type=int, default=8)
    parser.add_argument('--rescale-factor', type=float, default=8.0)
    parser.add_argument('--apc-shift', type=float, default=5.0)
    parser.add_argument('--seed', type=int, default=1680)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1680')
    parser.add_argument(
        '--clearml-task',
        default='m1680-s0-s1-vocabulary-transfer-audit',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1680] {message}', flush=True)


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
        task.connect(vars(args))
        return task
    except Exception as exc:  # pragma: no cover - optional service.
        log(f'ClearML unavailable: {exc}')
        return None


def sparsemax(values: torch.Tensor) -> torch.Tensor:
    """Project each final-axis row onto the probability simplex."""
    if values.ndim != 2:
        raise ValueError('sparsemax expects a two-dimensional tensor')
    sorted_values, _ = torch.sort(values, dim=1, descending=True)
    cumulative = torch.cumsum(sorted_values, dim=1) - 1.0
    ranks = torch.arange(
        1,
        values.shape[1] + 1,
        device=values.device,
        dtype=values.dtype,
    ).unsqueeze(0)
    support = ranks * sorted_values > cumulative
    support_size = support.sum(dim=1).clamp_min(1)
    row_index = torch.arange(values.shape[0], device=values.device)
    threshold = cumulative[row_index, support_size - 1]
    threshold = threshold / support_size.to(values.dtype)
    return torch.clamp(values - threshold.unsqueeze(1), min=0.0)


def zscore_transfer(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    source_float = source.float()
    target_float = target.float()
    target_std = target_float.std(unbiased=False)
    if target_std <= 0.0:
        raise ValueError('target bias must have nonzero standard deviation')
    standardized = (target_float - target_float.mean()) / target_std
    return (
        source_float.mean()
        + source_float.std(unbiased=False) * standardized
    )


def cosine_rows(values: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(values.float(), dim=1)


def token_maps(source_tokenizer: Any, target_tokenizer: Any) -> dict[str, Any]:
    source_vocab = source_tokenizer.get_vocab()
    target_vocab = target_tokenizer.get_vocab()
    overlap = sorted(
        set(source_vocab).intersection(target_vocab),
        key=target_vocab.__getitem__,
    )
    new_tokens = sorted(
        set(target_vocab).difference(source_vocab),
        key=target_vocab.__getitem__,
    )
    return {
        'source_vocab': source_vocab,
        'target_vocab': target_vocab,
        'overlap_tokens': overlap,
        'new_tokens': new_tokens,
        'source_overlap_ids': torch.tensor(
            [source_vocab[token] for token in overlap],
            dtype=torch.long,
        ),
        'target_overlap_ids': torch.tensor(
            [target_vocab[token] for token in overlap],
            dtype=torch.long,
        ),
        'target_new_ids': torch.tensor(
            [target_vocab[token] for token in new_tokens],
            dtype=torch.long,
        ),
    }


def topk_overlap(left: torch.Tensor, right: torch.Tensor, k: int) -> float:
    left_top = torch.topk(left, k=k, dim=1).indices.cpu().numpy()
    right_top = torch.topk(right, k=k, dim=1).indices.cpu().numpy()
    overlaps = [
        len(set(left_row).intersection(right_row)) / k
        for left_row, right_row in zip(left_top, right_top, strict=True)
    ]
    return float(np.mean(overlaps))


def pairwise_spearman(left: torch.Tensor, right: torch.Tensor) -> float:
    if len(left) < 3:
        return 0.0
    left_similarity = cosine_rows(left) @ cosine_rows(left).T
    right_similarity = cosine_rows(right) @ cosine_rows(right).T
    indices = torch.triu_indices(len(left), len(left), offset=1)
    result = stats.spearmanr(
        left_similarity[indices[0], indices[1]].cpu().numpy(),
        right_similarity[indices[0], indices[1]].cpu().numpy(),
    )
    return float(result.statistic)


def semantic_initialize(
    source_embeddings: torch.Tensor,
    target_embeddings: torch.Tensor,
    maps: dict[str, Any],
    *,
    chunk_size: int,
    topology_sample: int,
    topology_k: int,
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    device = source_embeddings.device
    source_overlap_ids = maps['source_overlap_ids'].to(device)
    target_overlap_ids = maps['target_overlap_ids'].to(device)
    target_new_ids = maps['target_new_ids'].to(device)
    source_anchors = source_embeddings[source_overlap_ids].float()
    target_anchors = target_embeddings[target_overlap_ids].float().to(device)
    normalized_target_anchors = cosine_rows(target_anchors)

    transferred = torch.empty(
        (len(maps['target_vocab']), source_embeddings.shape[1]),
        dtype=torch.float32,
        device=device,
    )
    transferred[target_overlap_ids] = source_anchors
    support_sizes: list[torch.Tensor] = []
    max_weights: list[torch.Tensor] = []

    for start in range(0, len(target_new_ids), chunk_size):
        current_ids = target_new_ids[start:start + chunk_size]
        target_rows = target_embeddings[current_ids].float()
        similarities = cosine_rows(target_rows) @ normalized_target_anchors.T
        weights = sparsemax(similarities)
        transferred[current_ids] = weights @ source_anchors
        support_sizes.append((weights > 0.0).sum(dim=1).cpu())
        max_weights.append(weights.max(dim=1).values.cpu())

    generator = torch.Generator(device='cpu').manual_seed(seed)
    sample_size = min(topology_sample, len(target_new_ids))
    sample_offsets = torch.randperm(
        len(target_new_ids),
        generator=generator,
    )[:sample_size]
    sample_ids = target_new_ids.cpu()[sample_offsets]
    target_sample = target_embeddings[sample_ids.to(device)].float()
    semantic_sample = transferred[sample_ids.to(device)]
    target_anchor_similarity = (
        cosine_rows(target_sample) @ normalized_target_anchors.T
    )
    source_anchor_similarity = (
        cosine_rows(semantic_sample) @ cosine_rows(source_anchors).T
    )
    mean_vector = source_anchors.mean(dim=0, keepdim=True)
    mean_similarity = cosine_rows(mean_vector) @ cosine_rows(source_anchors).T
    mean_similarity = mean_similarity.expand(sample_size, -1)

    support = torch.cat(support_sizes).float().numpy()
    maximum = torch.cat(max_weights).float().numpy()
    metrics = {
        'support_mean': float(support.mean()),
        'support_p95': float(np.quantile(support, 0.95)),
        'max_weight_mean': float(maximum.mean()),
        'pairwise_cosine_spearman': pairwise_spearman(
            target_sample,
            semantic_sample,
        ),
        'semantic_anchor_topk_overlap': topk_overlap(
            target_anchor_similarity,
            source_anchor_similarity,
            topology_k,
        ),
        'mean_control_anchor_topk_overlap': topk_overlap(
            target_anchor_similarity,
            mean_similarity,
            topology_k,
        ),
        'sample_size': sample_size,
        'topology_k': topology_k,
    }
    return transferred, metrics


def extract_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            yield stripped
    elif isinstance(value, dict):
        for key in ('query', 'pos', 'positive', 'text', 'negs', 'negatives'):
            if key in value:
                yield from extract_strings(value[key])
    elif isinstance(value, Sequence):
        for item in value:
            yield from extract_strings(item)


def load_texts(path: Path, limit: int) -> list[str]:
    texts: list[str] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            texts.extend(extract_strings(json.loads(line)))
            if len(texts) >= limit:
                return texts[:limit]
    if len(texts) < limit:
        raise ValueError(f'only found {len(texts)} texts; expected {limit}')
    return texts


def forward_inputs(model: Any, encoded: dict[str, torch.Tensor]) -> dict[str, Any]:
    accepted = set(inspect.signature(model.forward).parameters)
    return {key: value for key, value in encoded.items() if key in accepted}


@torch.no_grad()
def activation_profile(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    vocabulary_size = len(tokenizer)
    allowed = torch.ones(vocabulary_size, dtype=torch.bool, device=device)
    allowed[tokenizer.all_special_ids] = False
    df = torch.zeros(vocabulary_size, dtype=torch.int64)
    pooled_nonzeros: list[int] = []
    sampled_positive: list[np.ndarray] = []
    active_count = 0
    possible_count = 0

    for start in range(0, len(texts), batch_size):
        batch = list(texts[start:start + batch_size])
        encoded = tokenizer(
            batch,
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
        with context:
            logits = model(**forward_inputs(model, encoded)).logits.float()
        token_mask = encoded['attention_mask'].bool()
        valid_logits = logits[token_mask][:, allowed]
        positives = valid_logits > 0.0
        active_count += int(positives.sum().item())
        possible_count += int(valid_logits.numel())

        flat = valid_logits.flatten()
        stride = max(1, flat.numel() // 20000)
        sample = flat[::stride]
        sample = sample[sample > 0.0]
        sampled_positive.append(sample[:20000].cpu().numpy())

        masked_logits = logits.masked_fill(~token_mask.unsqueeze(-1), -math.inf)
        pooled = torch.log1p(torch.relu(masked_logits)).amax(dim=1)
        pooled[:, ~allowed] = 0.0
        active = pooled > 0.0
        df += active.sum(dim=0).cpu()
        pooled_nonzeros.extend(active.sum(dim=1).cpu().tolist())

    values = np.concatenate(sampled_positive)
    quantiles = np.quantile(values, [0.50, 0.90, 0.99])
    row_norms = model.get_output_embeddings().weight.detach().float().norm(dim=1)
    document_count = len(texts)
    return {
        'head_row_norm_mean': float(row_norms.mean().item()),
        'head_row_norm_max': float(row_norms.max().item()),
        'token_activation_rate': active_count / max(possible_count, 1),
        'pooled_nonzero_mean': float(np.mean(pooled_nonzeros)),
        'pooled_nonzero_p95': float(np.quantile(pooled_nonzeros, 0.95)),
        'active_vocabulary_fraction': float((df > 0).sum().item() / vocabulary_size),
        'sample_max_df': float(df.max().item() / document_count),
        'positive_logit_p50': float(quantiles[0]),
        'positive_logit_p90': float(quantiles[1]),
        'positive_logit_p99': float(quantiles[2]),
        'positive_logit_p99_p50': float(quantiles[2] / quantiles[0]),
        'finite': bool(np.isfinite(values).all()),
    }


def update_special_ids(model: Any, tokenizer: Any) -> None:
    assignments = {
        'pad_token_id': tokenizer.pad_token_id,
        'bos_token_id': tokenizer.cls_token_id,
        'eos_token_id': tokenizer.sep_token_id,
        'cls_token_id': tokenizer.cls_token_id,
        'sep_token_id': tokenizer.sep_token_id,
        'mask_token_id': tokenizer.mask_token_id,
    }
    for name, value in assignments.items():
        setattr(model.config, name, value)


def gate(payload: dict[str, Any]) -> dict[str, Any]:
    interface = payload['interface']
    topology = interface['semantic_topology']
    profiles = payload['activation_profiles']
    native_norm = profiles['native']['head_row_norm_mean']
    rescaled_norm = profiles['rescaled_k8']['head_row_norm_mean']
    vt_initial = profiles['vt_pre_apc']
    checks = {
        'source_norm_reproduced': abs(native_norm - 2.553) <= 0.05,
        'overlap_copy_exact': interface['overlap_copy_max_error'] <= 1.0e-6,
        'bias_mean_aligned': interface['bias_mean_error'] <= 1.0e-5,
        'bias_std_aligned': interface['bias_std_error'] <= 1.0e-5,
        'weights_tied': interface['weights_tied'],
        'semantic_pair_geometry': (
            topology['pairwise_cosine_spearman'] >= 0.10
        ),
        'semantic_anchor_geometry': (
            topology['semantic_anchor_topk_overlap'] >= 0.02
        ),
        'semantic_beats_mean': (
            topology['semantic_anchor_topk_overlap']
            - topology['mean_control_anchor_topk_overlap']
            >= 0.02
        ),
        'rescale_exact': abs(
            rescaled_norm - native_norm / payload['config']['rescale_factor']
        ) <= 1.0e-4,
        'vt_initial_activation_plateau': (
            0.30 <= vt_initial['token_activation_rate'] <= 0.50
        ),
        'vt_initial_long_tail': (
            vt_initial['positive_logit_p99_p50'] >= 2.0
        ),
        'all_profiles_finite': all(
            profile['finite'] for profile in profiles.values()
        ),
    }
    return {
        'checks': checks,
        'authorize_500_step_mlm': all(checks.values()),
    }


def markdown(payload: dict[str, Any]) -> str:
    topology = payload['interface']['semantic_topology']
    lines = [
        '# M1680 Vocabulary Transfer S0/S1 Audit',
        '',
        f"Decision: **{'PASS' if payload['gate']['authorize_500_step_mlm'] else 'STOP'}**",
        '',
        f"- Target vocabulary: `{payload['interface']['target_vocabulary_size']}`",
        f"- Exact overlap: `{payload['interface']['overlap_count']}` "
        f"(`{payload['interface']['overlap_fraction']:.4f}`)",
        f"- Semantic pairwise Spearman: `{topology['pairwise_cosine_spearman']:.6f}`",
        f"- Semantic/mean anchor overlap: "
        f"`{topology['semantic_anchor_topk_overlap']:.6f}` / "
        f"`{topology['mean_control_anchor_topk_overlap']:.6f}`",
        '',
        '| Arm | Head norm | Activation | Pooled nnz | Max DF | p99/p50 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, profile in payload['activation_profiles'].items():
        lines.append(
            f"| `{name}` | {profile['head_row_norm_mean']:.6f} | "
            f"{profile['token_activation_rate']:.6f} | "
            f"{profile['pooled_nonzero_mean']:.1f} | "
            f"{profile['sample_max_df']:.6f} | "
            f"{profile['positive_logit_p99_p50']:.3f} |"
        )
    lines.extend(['', '## Gate', ''])
    for name, passed in payload['gate']['checks'].items():
        lines.append(f"- `{name}`: `{'pass' if passed else 'fail'}`")
    lines.extend([
        '',
        'A pass authorizes only the fixed 500-step frozen-backbone MLM canary.',
        'It is not a retrieval or product promotion result.',
        '',
    ])
    return '\n'.join(lines)


def load_model(path: Path, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.float32,
    ).to(device)
    return tokenizer, model


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    task = init_clearml(args)
    texts = load_texts(args.data, args.sample_texts)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    log('profiling native and fixed k=8 ModernBERT controls')
    source_tokenizer, source_model = load_model(args.source_model, device)
    native_profile = activation_profile(
        source_model,
        source_tokenizer,
        texts,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    with torch.no_grad():
        source_model.get_output_embeddings().weight.div_(args.rescale_factor)
    rescaled_profile = activation_profile(
        source_model,
        source_tokenizer,
        texts,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    del source_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    log('building complete semantic vocabulary transfer')
    source_tokenizer, source_model = load_model(args.source_model, device)
    target_tokenizer, target_model = load_model(args.target_model, device)
    maps = token_maps(source_tokenizer, target_tokenizer)
    source_weight = source_model.get_input_embeddings().weight.detach()
    target_weight = target_model.get_input_embeddings().weight.detach()
    transferred_weight, topology = semantic_initialize(
        source_weight,
        target_weight,
        maps,
        chunk_size=args.semantic_chunk_size,
        topology_sample=args.topology_sample,
        topology_k=args.topology_k,
        seed=args.seed,
    )
    source_bias = source_model.get_output_embeddings().bias.detach()
    target_bias = target_model.get_output_embeddings().bias.detach()
    transferred_bias = zscore_transfer(source_bias, target_bias).to(device)
    source_mean = float(source_bias.float().mean().item())
    source_std = float(source_bias.float().std(unbiased=False).item())

    source_overlap_ids = maps['source_overlap_ids'].to(device)
    target_overlap_ids = maps['target_overlap_ids'].to(device)
    overlap_error = float(
        (
            transferred_weight[target_overlap_ids]
            - source_weight[source_overlap_ids].float()
        ).abs().max().item()
    )
    source_model.resize_token_embeddings(
        len(target_tokenizer),
        mean_resizing=False,
    )
    with torch.no_grad():
        source_model.get_input_embeddings().weight.copy_(transferred_weight)
        source_model.get_output_embeddings().bias.copy_(transferred_bias)
    source_model.tie_weights()
    update_special_ids(source_model, target_tokenizer)
    weights_tied = (
        source_model.get_input_embeddings().weight.data_ptr()
        == source_model.get_output_embeddings().weight.data_ptr()
    )
    del target_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    log('profiling transferred pre-APC and fixed c=5 APC shapes')
    vt_profile = activation_profile(
        source_model,
        target_tokenizer,
        texts,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    with torch.no_grad():
        source_model.get_output_embeddings().bias.sub_(args.apc_shift)
    apc_profile = activation_profile(
        source_model,
        target_tokenizer,
        texts,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    with torch.no_grad():
        source_model.get_output_embeddings().bias.add_(args.apc_shift)

    model_dir = args.output_dir / 'vt_semantic_init_model'
    source_model.save_pretrained(model_dir, safe_serialization=True)
    target_tokenizer.save_pretrained(model_dir)
    payload = {
        'schema': SCHEMA,
        'config': {
            'source_model': str(args.source_model),
            'target_model': str(args.target_model),
            'data': str(args.data),
            'sample_texts': args.sample_texts,
            'max_length': args.max_length,
            'rescale_factor': args.rescale_factor,
            'apc_shift': args.apc_shift,
            'seed': args.seed,
        },
        'interface': {
            'source_vocabulary_size': len(source_tokenizer),
            'target_vocabulary_size': len(target_tokenizer),
            'overlap_count': len(maps['overlap_tokens']),
            'overlap_fraction': (
                len(maps['overlap_tokens']) / len(target_tokenizer)
            ),
            'new_token_count': len(maps['new_tokens']),
            'overlap_copy_max_error': overlap_error,
            'bias_mean_error': abs(
                float(transferred_bias.mean().item()) - source_mean
            ),
            'bias_std_error': abs(
                float(transferred_bias.std(unbiased=False).item()) - source_std
            ),
            'weights_tied': weights_tied,
            'semantic_topology': topology,
            'saved_model': str(model_dir),
        },
        'activation_profiles': {
            'native': native_profile,
            'rescaled_k8': rescaled_profile,
            'vt_pre_apc': vt_profile,
            'vt_apc_c5': apc_profile,
        },
    }
    payload['gate'] = gate(payload)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        markdown(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('m1680_summary', payload)
        task.close()
    log(
        'decision='
        f"{'authorize_mlm' if payload['gate']['authorize_500_step_mlm'] else 'stop'}"
    )


if __name__ == '__main__':
    main()
