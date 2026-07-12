#!/usr/bin/env python3
"""Fit and validate one disjoint qrels-free APC quantile."""

from __future__ import annotations

import argparse
import inspect
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audit_m1680_vocabulary_transfer import activation_profile, load_texts
from train_m1680_vocabulary_adaptation import load_wikitext


SCHEMA = 'm1680b_disjoint_quantile_apc_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--wikitext', type=Path, nargs='+', required=True)
    parser.add_argument('--msmarco-data', type=Path, required=True)
    parser.add_argument('--m1680-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--training-consumed', type=int, default=32064)
    parser.add_argument('--calibration-texts', type=int, default=64)
    parser.add_argument('--heldout-texts', type=int, default=64)
    parser.add_argument('--msmarco-texts', type=int, default=64)
    parser.add_argument('--target-activation', type=float, default=0.40)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--min-text-characters', type=int, default=64)
    parser.add_argument('--samples-per-batch', type=int, default=200000)
    parser.add_argument('--seed', type=int, default=1681)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--clearml-project', default='II42/M1680')
    parser.add_argument(
        '--clearml-task',
        default='m1680b-disjoint-quantile-apc',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1680b] {message}', flush=True)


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
        task.connect({
            key: [str(item) for item in value]
            if isinstance(value, list) and value and isinstance(value[0], Path)
            else str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        })
        return task
    except Exception as exc:  # pragma: no cover - optional service.
        log(f'ClearML unavailable: {exc}')
        return None


def quantile_shift(values: np.ndarray, target_activation: float) -> float:
    if values.ndim != 1 or not len(values):
        raise ValueError('APC requires a nonempty one-dimensional sample')
    if not 0.0 < target_activation < 1.0:
        raise ValueError('target activation must be between zero and one')
    return float(np.quantile(values, 1.0 - target_activation))


def model_inputs(model: Any, encoded: dict[str, torch.Tensor]) -> dict[str, Any]:
    accepted = set(inspect.signature(model.forward).parameters)
    return {key: value for key, value in encoded.items() if key in accepted}


@torch.no_grad()
def sample_logits(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int,
    batch_size: int,
    samples_per_batch: int,
) -> np.ndarray:
    model.eval()
    allowed = torch.ones(len(tokenizer), dtype=torch.bool, device=device)
    allowed[tokenizer.all_special_ids] = False
    samples: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            list(texts[start:start + batch_size]),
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
            logits = model(**model_inputs(model, encoded)).logits.float()
        valid = logits[encoded['attention_mask'].bool()][:, allowed].flatten()
        stride = max(1, valid.numel() // samples_per_batch)
        samples.append(valid[::stride][:samples_per_batch].cpu().numpy())
    return np.concatenate(samples)


def inherited_checks(summary: dict[str, Any]) -> dict[str, bool]:
    initial = summary['evaluations']['0']['mlm']
    final = summary['evaluations'][str(summary['config']['steps'])]
    return {
        'overall_mlm_improves': (
            final['mlm']['loss'] <= initial['loss'] * 0.95
        ),
        'new_token_mlm_improves': (
            final['mlm']['new_token_loss']
            <= initial['new_token_loss'] * 0.95
        ),
        'overlap_geometry_preserved': (
            final['embedding_drift']['overlap_cosine_mean'] >= 0.95
        ),
        'new_geometry_preserved': (
            final['embedding_drift']['new_cosine_mean'] >= 0.90
        ),
    }


def calibration_gate(payload: dict[str, Any]) -> dict[str, Any]:
    checks = dict(payload['inherited_checks'])
    checks.update({
        'shift_finite': bool(np.isfinite(payload['fitted_shift'])),
        'shift_bounded': abs(payload['fitted_shift']) <= 5.0,
        'weights_tied': payload['weights_tied'],
    })
    for name, profile in payload['profiles'].items():
        checks[f'{name}_activation_plateau'] = (
            0.30 <= profile['token_activation_rate'] <= 0.50
        )
        checks[f'{name}_long_tail'] = (
            profile['positive_logit_p99_p50'] >= 2.0
        )
        checks[f'{name}_finite'] = profile['finite']
    return {
        'checks': checks,
        'authorize_retrieval_canary': all(checks.values()),
    }


def markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M1680B Disjoint Quantile APC',
        '',
        f"Decision: **{'PASS' if payload['gate']['authorize_retrieval_canary'] else 'STOP'}**",
        '',
        f"- Closed-form shift: `{payload['fitted_shift']:.6f}`",
        f"- Calibration sample activation estimate: "
        f"`{payload['calibration_sample_activation']:.6f}`",
        '',
        '| Surface | Activation | Pooled nnz | p99/p50 |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name, profile in payload['profiles'].items():
        lines.append(
            f"| `{name}` | {profile['token_activation_rate']:.6f} | "
            f"{profile['pooled_nonzero_mean']:.1f} | "
            f"{profile['positive_logit_p99_p50']:.3f} |"
        )
    lines.extend(['', '## Gate', ''])
    for name, passed in payload['gate']['checks'].items():
        lines.append(f"- `{name}`: `{'pass' if passed else 'fail'}`")
    lines.extend([
        '',
        'A pass authorizes only one paired standard retrieval canary.',
        '',
    ])
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    task = init_clearml(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.float32,
    ).to(device)
    required = (
        args.training_consumed
        + args.calibration_texts
        + args.heldout_texts
    )
    texts = load_wikitext(
        args.wikitext,
        required=required,
        minimum_characters=args.min_text_characters,
        seed=args.seed,
    )
    calibration = texts[
        args.training_consumed:
        args.training_consumed + args.calibration_texts
    ]
    heldout = texts[
        args.training_consumed + args.calibration_texts:
        required
    ]
    msmarco = load_texts(args.msmarco_data, args.msmarco_texts)

    values = sample_logits(
        model,
        tokenizer,
        calibration,
        device=device,
        max_length=args.max_length,
        batch_size=args.batch_size,
        samples_per_batch=args.samples_per_batch,
    )
    shift = quantile_shift(values, args.target_activation)
    log(f'fitted closed-form shift={shift:.6f}')
    bias = model.get_output_embeddings().bias
    with torch.no_grad():
        bias.sub_(shift)
    profiles = {
        'calibration': activation_profile(
            model,
            tokenizer,
            calibration,
            device=device,
            max_length=args.max_length,
            batch_size=args.batch_size,
        ),
        'wikitext_heldout': activation_profile(
            model,
            tokenizer,
            heldout,
            device=device,
            max_length=args.max_length,
            batch_size=args.batch_size,
        ),
        'msmarco_unlabeled': activation_profile(
            model,
            tokenizer,
            msmarco,
            device=device,
            max_length=args.max_length,
            batch_size=args.batch_size,
        ),
    }
    output_model = args.output_dir / 'quantile_apc_model'
    model.save_pretrained(output_model, safe_serialization=True)
    tokenizer.save_pretrained(output_model)
    with args.m1680_summary.open(encoding='utf-8') as handle:
        m1680_summary = json.load(handle)
    payload = {
        'schema': SCHEMA,
        'config': {
            'model_path': str(args.model_path),
            'wikitext': [str(path) for path in args.wikitext],
            'msmarco_data': str(args.msmarco_data),
            'training_consumed': args.training_consumed,
            'calibration_texts': args.calibration_texts,
            'heldout_texts': args.heldout_texts,
            'msmarco_texts': args.msmarco_texts,
            'target_activation': args.target_activation,
            'seed': args.seed,
        },
        'fitted_shift': shift,
        'calibration_sample_activation': float((values > shift).mean()),
        'weights_tied': (
            model.get_input_embeddings().weight.data_ptr()
            == model.get_output_embeddings().weight.data_ptr()
        ),
        'inherited_checks': inherited_checks(m1680_summary),
        'profiles': profiles,
        'artifact': str(output_model),
    }
    payload['gate'] = calibration_gate(payload)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        markdown(payload),
        encoding='utf-8',
    )
    if task is not None:
        task.upload_artifact('m1680b_summary', payload)
        task.close()
    log(
        'decision='
        f"{'authorize_retrieval' if payload['gate']['authorize_retrieval_canary'] else 'stop'}"
    )


if __name__ == '__main__':
    main()
