#!/usr/bin/env python3
"""Encode JSONL text rows with the deterministic M549U first-stage surface.

This is the engineering wrapper for the validated M549U.1 route:

    raw text -> official PPLX SentenceTransformer root
             -> L2 normalize
             -> M549 tail768_1p025625 compiler

It intentionally does not train anything and does not use BM25, qrels, or
ranking loss.  Later trainable output-head work should match this surface
before trying to improve it.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, TextIO

import numpy as np


DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
M549_TAIL_IDENTITY_DIMS = 768
M549_TAIL_GAMMA = 1.02562527


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Encode JSONL text rows into deterministic M549U vectors.',
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        '--model-revision',
        default='',
        help='Optional Hugging Face model revision for reproducible reruns.',
    )
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--id-field', default='id')
    parser.add_argument('--text-field', default='text')
    parser.add_argument(
        '--trust-remote-code',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        '--max-seq-length',
        type=int,
        default=0,
        help='Set to 0 to preserve the official SentenceTransformer default.',
    )
    parser.add_argument(
        '--max-text-chars',
        type=int,
        default=6000,
        help='Text character cap used before root encoding; 0 means no cap.',
    )
    parser.add_argument(
        '--line-start',
        type=int,
        default=1,
        help='1-based inclusive input line to start encoding from.',
    )
    parser.add_argument(
        '--line-end',
        type=int,
        default=0,
        help='1-based inclusive input line to stop at; 0 means no limit.',
    )
    parser.add_argument(
        '--include-root',
        action='store_true',
        help='Also write the normalized official ST root vector.',
    )
    parser.add_argument(
        '--tail-identity-dims',
        type=int,
        default=M549_TAIL_IDENTITY_DIMS,
        help='Keep this many strongest root coordinates unchanged.',
    )
    parser.add_argument(
        '--tail-gamma',
        type=float,
        default=M549_TAIL_GAMMA,
        help='Apply this monotonic power to non-identity tail coordinates.',
    )
    parser.add_argument(
        '--compiler-name',
        default='tail768_1p025625',
        help='Name recorded in output metadata for this compiler surface.',
    )
    parser.add_argument(
        '--compiler-checkpoint',
        type=Path,
        default=None,
        help='Optional M549U trained compiler checkpoint to apply.',
    )
    parser.add_argument(
        '--compiler-device',
        default='',
        help='Device for a trained compiler checkpoint; defaults to --device.',
    )
    parser.add_argument(
        '--sparse-active-dims',
        type=int,
        default=0,
        help='Also write top-|value| active indices and values; 0 disables.',
    )
    parser.add_argument(
        '--emit-product-atoms',
        action='store_true',
        help=(
            'Also write ii42 model-backed index atom arrays from the M549U '
            'surface.  This is the bridge into the existing evidence atom '
            'generation path, not a separate fusion evaluator.'
        ),
    )
    parser.add_argument(
        '--product-atom-active-dims',
        type=int,
        default=0,
        help=(
            'Top-|value| semantic coordinates to emit as product atoms.  '
            'Defaults to --sparse-active-dims when set, otherwise 128.'
        ),
    )
    parser.add_argument(
        '--semantic-atom-scale',
        type=float,
        default=1.0,
        help='Multiplier applied to emitted semantic atom weights.',
    )
    parser.add_argument(
        '--semantic-atom-source',
        type=int,
        default=1,
        help='atom_sources value for emitted M549U semantic atoms.',
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Append only rows whose id is not already present in output.',
    )
    parser.add_argument(
        '--progress-every',
        type=int,
        default=1000,
        help='Print progress every N encoded rows.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m549u-encode] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for row in iter_jsonl(path):
        row_id = row.get('id')
        if row_id is not None:
            ids.add(str(row_id))
    return ids


def truncate_text(text: str, max_text_chars: int) -> str:
    if max_text_chars <= 0 or len(text) <= max_text_chars:
        return text
    return text[:max_text_chars]


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    values = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1.0e-12)).astype(np.float32)


def m549_tail_support_target(
    dense: np.ndarray,
    *,
    tail_gamma: float,
    tail_identity_dims: int,
) -> np.ndarray:
    matrix = dense.astype(np.float32, copy=False)
    transformed = np.sign(matrix) * np.power(
        np.maximum(np.abs(matrix), 1.0e-12),
        tail_gamma,
    )
    top_k = min(tail_identity_dims, matrix.shape[1])
    if top_k >= matrix.shape[1]:
        return l2_normalize(matrix.copy())
    indices = np.argpartition(np.abs(matrix), -top_k, axis=1)[:, -top_k:]
    row_indices = np.arange(matrix.shape[0])[:, None]
    transformed[row_indices, indices] = matrix[row_indices, indices]
    return l2_normalize(transformed.astype(np.float32, copy=False))


def active_indices_and_values(
    vector: np.ndarray,
    active_dims: int,
) -> tuple[list[int], list[float]]:
    if active_dims <= 0:
        return [], []
    count = min(active_dims, vector.shape[0])
    indices = np.argpartition(np.abs(vector), -count)[-count:]
    order = np.argsort(-np.abs(vector[indices]))
    active = indices[order].astype(np.int64)
    return active.tolist(), vector[active].astype(float).tolist()


def signed_coordinate_product_atoms(
    vector: np.ndarray,
    *,
    active_dims: int,
    scale: float,
    source: int,
) -> tuple[list[int], list[float], list[int]]:
    """Compile a signed dense-like support vector into positive atom impacts.

    Evidence atom generations require nonnegative impacts.  The sign is
    therefore carried by the atom id: positive dim d maps to 2*d and negative
    dim d maps to 2*d+1.  Query and document sides must use the same convention.
    """

    indices, values = active_indices_and_values(vector, active_dims)
    atom_ids: list[int] = []
    atom_weights: list[float] = []
    atom_sources: list[int] = []
    for index, value in zip(indices, values, strict=True):
        if value == 0.0 or not math.isfinite(value):
            continue
        atom_ids.append(int(index) * 2 + (0 if value > 0.0 else 1))
        atom_weights.append(abs(float(value)) * scale)
        atom_sources.append(source)
    return atom_ids, atom_weights, atom_sources


def load_trained_compiler(
    checkpoint_path: Path,
    *,
    device_name: str,
    projection_side: str = 'doc',
) -> tuple[Any, dict[str, Any]]:
    import math

    import torch
    import torch.nn.functional as F
    from torch import nn

    class TailPowerCompiler(nn.Module):
        def __init__(
            self,
            *,
            identity_dims: int,
            init_gamma: float,
            learn_gamma: bool,
        ) -> None:
            super().__init__()
            self.identity_dims = int(identity_dims)
            self.log_gamma = nn.Parameter(
                torch.tensor(math.log(init_gamma), dtype=torch.float32),
            )
            self.log_gamma.requires_grad = bool(learn_gamma)

        def forward(self, dense: torch.Tensor) -> torch.Tensor:
            root = F.normalize(dense.float(), dim=1, eps=1.0e-12)
            gamma = torch.exp(self.log_gamma).clamp(0.01, 100.0)
            transformed = (
                root.sign() * root.abs().clamp_min(1.0e-12).pow(gamma)
            )
            if 0 < self.identity_dims < root.shape[1]:
                indices = torch.topk(
                    root.abs(),
                    k=self.identity_dims,
                    dim=1,
                ).indices
                transformed = transformed.scatter(
                    1,
                    indices,
                    root.gather(1, indices),
                )
            elif self.identity_dims >= root.shape[1]:
                transformed = root
            return F.normalize(transformed, dim=1, eps=1.0e-12)

    class ActiveLockedTailPowerCompiler(nn.Module):
        def __init__(
            self,
            *,
            active_dims: int,
            identity_dims: int,
            init_gamma: float,
            learn_gamma: bool,
            lock_margin: float,
            target_gamma: float,
        ) -> None:
            super().__init__()
            self.active_dims = int(active_dims)
            self.identity_dims = int(identity_dims)
            self.lock_margin = float(lock_margin)
            self.target_gamma = float(target_gamma)
            self.log_gamma = nn.Parameter(
                torch.tensor(math.log(init_gamma), dtype=torch.float32),
            )
            self.log_gamma.requires_grad = bool(learn_gamma)

        def _tail_power(
            self,
            root: torch.Tensor,
            gamma: torch.Tensor,
            identity_indices: torch.Tensor,
        ) -> torch.Tensor:
            transformed = (
                root.sign() * root.abs().clamp_min(1.0e-12).pow(gamma)
            )
            if identity_indices.shape[1] >= root.shape[1]:
                transformed = root
            elif identity_indices.shape[1] > 0:
                transformed = transformed.scatter(
                    1,
                    identity_indices,
                    root.gather(1, identity_indices),
                )
            return transformed

        def _numpy_masks(
            self,
            root: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            root_np = root.detach().cpu().numpy().astype(np.float32, copy=False)
            identity_count = min(self.identity_dims, root_np.shape[1])
            if identity_count <= 0 or identity_count >= root_np.shape[1]:
                identity = np.tile(
                    np.arange(root_np.shape[1]),
                    (root_np.shape[0], 1),
                )
            else:
                identity = np.argpartition(
                    np.abs(root_np),
                    -identity_count,
                    axis=1,
                )[:, -identity_count:]
            target = m549_tail_support_target(
                root_np,
                tail_gamma=M549_TAIL_GAMMA,
                tail_identity_dims=M549_TAIL_IDENTITY_DIMS,
            )
            active_indices = []
            for vector in target:
                indices, _ = active_indices_and_values(vector, self.active_dims)
                active_indices.append(indices)
            return (
                torch.as_tensor(identity, dtype=torch.long, device=root.device),
                torch.as_tensor(
                    active_indices,
                    dtype=torch.long,
                    device=root.device,
                ),
            )

        def forward(self, dense: torch.Tensor) -> torch.Tensor:
            root = F.normalize(dense.float(), dim=1, eps=1.0e-12)
            identity_indices, active_indices = self._numpy_masks(root)
            gamma = torch.exp(self.log_gamma).clamp(0.01, 100.0)
            transformed = self._tail_power(root, gamma, identity_indices)
            if 0 < self.active_dims < root.shape[1]:
                active_mask = torch.zeros_like(transformed, dtype=torch.bool)
                active_mask = active_mask.scatter(1, active_indices, True)
                inactive_abs = transformed.abs().masked_fill(active_mask, 0.0)
                inactive_ceiling = inactive_abs.amax(dim=1, keepdim=True)
                active_abs = transformed.abs().gather(1, active_indices)
                margin = max(0.0, self.lock_margin)
                offsets = torch.linspace(
                    self.active_dims,
                    1,
                    steps=self.active_dims,
                    dtype=transformed.dtype,
                    device=transformed.device,
                )
                offsets = offsets.unsqueeze(0) * max(margin, 1.0e-8)
                locked_floor = inactive_ceiling + margin + offsets
                locked_abs = torch.maximum(active_abs, locked_floor)
                active_sign = transformed.gather(1, active_indices).sign()
                active_sign = torch.where(
                    active_sign == 0.0,
                    root.gather(1, active_indices).sign(),
                    active_sign,
                )
                transformed = transformed.scatter(
                    1,
                    active_indices,
                    active_sign * locked_abs,
                )
            return F.normalize(transformed, dim=1, eps=1.0e-12)

    class DeltaCompiler(nn.Module):
        def __init__(
            self,
            *,
            dense_dims: int,
            hidden_dims: int,
            delta_scale: float,
            dropout: float,
        ) -> None:
            super().__init__()
            self.delta_scale = float(delta_scale)
            if hidden_dims > 0:
                self.net = nn.Sequential(
                    nn.LayerNorm(dense_dims),
                    nn.Dropout(dropout),
                    nn.Linear(dense_dims, hidden_dims),
                    nn.GELU(),
                    nn.LayerNorm(hidden_dims),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dims, dense_dims, bias=False),
                )
            else:
                self.net = nn.Linear(dense_dims, dense_dims, bias=False)

        def forward(self, dense: torch.Tensor) -> torch.Tensor:
            root = F.normalize(dense.float(), dim=1, eps=1.0e-12)
            support = root + self.delta_scale * self.net(root)
            return F.normalize(support, dim=1, eps=1.0e-12)

    class DreamLiteProjectionCompiler(nn.Module):
        def __init__(
            self,
            *,
            active_dims: int,
            coordinate_gain_clip: float,
            dense_dims: int,
            hidden_dims: int,
            packing_temperature: float,
            residual_scale: float,
            side: str,
            state_dict: dict[str, Any],
            variant: str,
        ) -> None:
            super().__init__()
            from research_sae_m551_dream_lite_posting import (
                DreamLitePostingEncoder,
            )

            if side not in {'doc', 'query'}:
                raise ValueError(
                    'DreamLite compiler projection side must be doc or query',
                )
            support_weights = None
            if 'support_weights' in state_dict:
                support_weights = state_dict['support_weights']
                if hasattr(support_weights, 'detach'):
                    support_weights = support_weights.detach().cpu().numpy()
            self.side = side
            self.encoder = DreamLitePostingEncoder(
                dense_dims,
                hidden_dims,
                residual_scale,
                variant,
                active_dims,
                coordinate_gain_clip,
                support_weights=support_weights,
                packing_temperature=packing_temperature,
            )
            self.encoder.load_state_dict(state_dict)

        def forward(self, dense: torch.Tensor) -> torch.Tensor:
            root = F.normalize(dense.float(), dim=1, eps=1.0e-12)
            if self.side == 'query':
                return self.encoder.project_queries(root)
            return self.encoder.project_docs(root)

    def infer_dream_lite_dense_dims(state_dict: dict[str, Any]) -> int:
        preferred_keys = [
            'doc_layer.norm.weight',
            'query_layer.norm.weight',
            'doc_layer.log_gain',
            'query_layer.log_gain',
            'support_weights',
        ]
        for key in preferred_keys:
            tensor = state_dict.get(key)
            if tensor is not None and hasattr(tensor, 'shape') and tensor.ndim == 1:
                return int(tensor.shape[0])
        for tensor in state_dict.values():
            if not hasattr(tensor, 'shape'):
                continue
            if tensor.ndim == 2:
                return int(max(tensor.shape))
            if tensor.ndim == 1:
                return int(tensor.shape[0])
        return 0

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = dict(checkpoint.get('config') or {})
    mode = str(config.get('compiler_mode') or '')
    state_dict = checkpoint['state_dict']
    if not mode and config.get('variant'):
        mode = 'dream_lite_projection'
    dense_dims = int(
        config.get('dense_dims')
        or config.get('input_dims')
        or infer_dream_lite_dense_dims(state_dict)
        or 0
    )
    if dense_dims <= 0:
        raise ValueError('compiler checkpoint is missing dense_dims')
    if mode == 'tail_power':
        compiler = TailPowerCompiler(
            identity_dims=int(config.get('tail_identity_dims') or 768),
            init_gamma=float(config.get('init_gamma') or 1.0),
            learn_gamma=bool(config.get('learn_gamma', True)),
        )
    elif mode == 'active_locked_tail_power':
        compiler = ActiveLockedTailPowerCompiler(
            active_dims=int(config.get('active_dims') or 128),
            identity_dims=int(config.get('tail_identity_dims') or 768),
            init_gamma=float(config.get('init_gamma') or 1.0),
            learn_gamma=bool(config.get('learn_gamma', True)),
            lock_margin=float(config.get('active_lock_margin') or 1.0e-8),
            target_gamma=float(config.get('target_gamma') or M549_TAIL_GAMMA),
        )
    elif mode == 'delta':
        compiler = DeltaCompiler(
            dense_dims=dense_dims,
            delta_scale=float(config.get('delta_scale') or 0.1),
            dropout=float(config.get('dropout') or 0.0),
            hidden_dims=int(config.get('delta_hidden_dims') or 0),
        )
    elif mode == 'dream_lite_projection':
        compiler = DreamLiteProjectionCompiler(
            active_dims=int(config.get('active_dims') or 128),
            coordinate_gain_clip=float(config.get('coordinate_gain_clip') or 0.0),
            dense_dims=dense_dims,
            hidden_dims=int(config.get('hidden_dims') or 0),
            packing_temperature=float(config.get('packing_temperature') or 0.08),
            residual_scale=float(config.get('residual_scale') or 0.0),
            side=str(projection_side),
            state_dict=state_dict,
            variant=str(config.get('variant') or ''),
        )
    else:
        raise ValueError(f'unsupported compiler mode in checkpoint: {mode}')
    if mode != 'dream_lite_projection':
        compiler.load_state_dict(state_dict)
    device = torch.device(device_name)
    compiler.to(device)
    compiler.eval()
    return compiler, checkpoint


def apply_trained_compiler(
    root_matrix: np.ndarray,
    *,
    batch_size: int,
    compiler: Any,
    device_name: str,
) -> np.ndarray:
    import torch

    device = torch.device(device_name)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(root_matrix), batch_size):
            batch = torch.tensor(
                root_matrix[start:start + batch_size],
                dtype=torch.float32,
                device=device,
            )
            chunks.append(compiler(batch).detach().cpu().numpy())
    if not chunks:
        return np.empty_like(root_matrix)
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def tail_power_config_from_checkpoint(
    checkpoint: dict[str, Any],
) -> tuple[float, int]:
    config = dict(checkpoint.get('config') or {})
    state = checkpoint.get('state_dict') or {}
    identity_dims = int(
        config.get('tail_identity_dims')
        or config.get('identity_dims')
        or M549_TAIL_IDENTITY_DIMS,
    )
    if 'log_gamma' in state:
        log_gamma = state['log_gamma']
        if hasattr(log_gamma, 'detach'):
            value = float(log_gamma.detach().cpu().reshape(-1)[0].item())
        else:
            value = float(np.asarray(log_gamma).reshape(-1)[0])
        gamma = math.exp(value)
    else:
        gamma = float(
            config.get('learned_gamma')
            or config.get('init_gamma')
            or config.get('target_gamma')
            or M549_TAIL_GAMMA,
        )
    return gamma, identity_dims


def load_encoder(args: argparse.Namespace) -> Any:
    from sentence_transformers import SentenceTransformer

    model_kwargs: dict[str, Any] = {
        'device': args.device,
        'trust_remote_code': args.trust_remote_code,
    }
    if args.model_revision:
        model_kwargs['revision'] = args.model_revision
    model = SentenceTransformer(args.model_name, **model_kwargs)
    if hasattr(model, 'max_seq_length') and args.max_seq_length > 0:
        model.max_seq_length = args.max_seq_length
        log(f'override max_seq_length={args.max_seq_length}')
    else:
        log('preserve SentenceTransformer default max_seq_length')
    return model


class M549UUnifiedEncoder:
    """Single-call M549U first-stage encoder.

    The class keeps the dense root and output compiler in one engineering
    surface: callers provide text and receive M549-equivalent support vectors.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        compiler_bundle: tuple[Any, dict[str, Any]] | None,
        compiler_checkpoint: Path | None,
        compiler_device: str,
        device: str,
        max_text_chars: int,
        model: Any,
        tail_gamma: float,
        tail_identity_dims: int,
    ) -> None:
        self.batch_size = batch_size
        self.compiler_bundle = compiler_bundle
        self.compiler_checkpoint = compiler_checkpoint
        self.compiler_device = compiler_device or device
        self.device = device
        self.max_text_chars = max_text_chars
        self.model = model
        self.tail_gamma = tail_gamma
        self.tail_identity_dims = tail_identity_dims

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> 'M549UUnifiedEncoder':
        model = load_encoder(args)
        compiler_bundle = None
        if args.compiler_checkpoint is not None:
            compiler_device = args.compiler_device or args.device
            compiler_bundle = load_trained_compiler(
                args.compiler_checkpoint,
                device_name=compiler_device,
            )
            log(f'loaded compiler checkpoint {args.compiler_checkpoint}')
        return cls(
            batch_size=args.batch_size,
            compiler_bundle=compiler_bundle,
            compiler_checkpoint=args.compiler_checkpoint,
            compiler_device=args.compiler_device,
            device=args.device,
            max_text_chars=args.max_text_chars,
            model=model,
            tail_gamma=args.tail_gamma,
            tail_identity_dims=args.tail_identity_dims,
        )

    def encode(
        self,
        texts: list[str],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        root = self.model.encode(
            [
                truncate_text(text, self.max_text_chars)
                for text in texts
            ],
            batch_size=self.batch_size,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        root_matrix = l2_normalize(np.asarray(root, dtype=np.float32))
        applied_tail_gamma = self.tail_gamma
        applied_tail_identity_dims = self.tail_identity_dims

        if self.compiler_bundle is None:
            support_matrix = m549_tail_support_target(
                root_matrix,
                tail_gamma=applied_tail_gamma,
                tail_identity_dims=applied_tail_identity_dims,
            )
            compiler_config: dict[str, Any] = {
                'checkpoint': None,
                'mode': 'tail_power_static',
                'tail_gamma': applied_tail_gamma,
                'tail_identity_dims': applied_tail_identity_dims,
            }
        else:
            compiler, checkpoint = self.compiler_bundle
            checkpoint_config = dict(checkpoint.get('config') or {})
            if str(checkpoint_config.get('compiler_mode') or '') == 'tail_power':
                (
                    applied_tail_gamma,
                    applied_tail_identity_dims,
                ) = tail_power_config_from_checkpoint(checkpoint)
                support_matrix = m549_tail_support_target(
                    root_matrix,
                    tail_gamma=applied_tail_gamma,
                    tail_identity_dims=applied_tail_identity_dims,
                )
            else:
                support_matrix = apply_trained_compiler(
                    root_matrix,
                    batch_size=self.batch_size,
                    compiler=compiler,
                    device_name=self.compiler_device,
                )
            compiler_config = {
                'checkpoint': str(self.compiler_checkpoint),
                'config': checkpoint_config,
                'mode': 'trained_checkpoint',
                'tail_gamma': applied_tail_gamma,
                'tail_identity_dims': applied_tail_identity_dims,
            }
        return root_matrix, support_matrix, compiler_config


def encode_batch(
    *,
    args: argparse.Namespace,
    batch: list[dict[str, Any]],
    encoder: M549UUnifiedEncoder,
    output: TextIO,
) -> int:
    texts = [
        truncate_text(str(row.get(args.text_field) or ''), args.max_text_chars)
        for row in batch
    ]
    root_matrix, support_matrix, compiler_config = encoder.encode(texts)
    applied_tail_gamma = compiler_config['tail_gamma']
    applied_tail_identity_dims = compiler_config['tail_identity_dims']
    atom_active_dims = resolved_product_atom_active_dims(args)

    for row, text, root_vector, support_vector in zip(
        batch,
        texts,
        root_matrix,
        support_matrix,
        strict=True,
    ):
        metadata = row.get('metadata') or {}
        if not isinstance(metadata, dict):
            metadata = {}
        payload: dict[str, Any] = {
            'embedding': support_vector.astype(float).tolist(),
            'id': str(row[args.id_field]),
            'metadata': {
                **metadata,
                'm549u': {
                    'active_dims': args.sparse_active_dims,
                    'compiler_name': args.compiler_name,
                    'compiler': compiler_config,
                    'max_seq_length_override': args.max_seq_length,
                    'max_text_chars': args.max_text_chars,
                    'model_name': args.model_name,
                    'model_revision': args.model_revision,
                    'root_normalized': True,
                    'tail_gamma': applied_tail_gamma,
                    'tail_identity_dims': applied_tail_identity_dims,
                    'transform': (
                        f'tail:{applied_tail_identity_dims}:'
                        f'{applied_tail_gamma}'
                    ),
                },
            },
            'text': text,
        }
        if args.include_root:
            payload['root_embedding'] = root_vector.astype(float).tolist()
        if args.sparse_active_dims > 0:
            indices, values = active_indices_and_values(
                support_vector,
                args.sparse_active_dims,
            )
            payload['active_indices'] = indices
            payload['active_values'] = values
        if args.emit_product_atoms:
            atom_ids, atom_weights, atom_sources = (
                signed_coordinate_product_atoms(
                    support_vector,
                    active_dims=atom_active_dims,
                    scale=args.semantic_atom_scale,
                    source=args.semantic_atom_source,
                )
            )
            payload['atom_ids'] = atom_ids
            payload['atom_weights'] = atom_weights
            payload['atom_impacts'] = atom_weights
            payload['atom_sources'] = atom_sources
            payload['atom_metadata'] = {
                'active_dims': atom_active_dims,
                'atom_id_convention': 'signed_coordinate_v1',
                'namespace': 'm549u_signed_coordinate_v1',
                'negative_atom_id': '2 * dim + 1',
                'positive_atom_id': '2 * dim',
                'semantic_atom_scale': args.semantic_atom_scale,
                'semantic_atom_source': args.semantic_atom_source,
                'source_name': 'm549u_semantic',
            }
        output.write(json.dumps(payload, sort_keys=True) + '\n')
    return len(batch)


def resolved_product_atom_active_dims(args: argparse.Namespace) -> int:
    if args.product_atom_active_dims > 0:
        return args.product_atom_active_dims
    if args.sparse_active_dims > 0:
        return args.sparse_active_dims
    return 128


def validate_args(args: argparse.Namespace) -> None:
    if args.line_start < 1:
        raise ValueError('--line-start must be >= 1')
    if args.line_end and args.line_end < args.line_start:
        raise ValueError('--line-end must be 0 or >= --line-start')
    if args.batch_size <= 0:
        raise ValueError('--batch-size must be positive')
    if args.sparse_active_dims < 0:
        raise ValueError('--sparse-active-dims must be >= 0')
    if args.tail_identity_dims < 0:
        raise ValueError('--tail-identity-dims must be >= 0')
    if args.tail_gamma <= 0.0:
        raise ValueError('--tail-gamma must be positive')
    if args.product_atom_active_dims < 0:
        raise ValueError('--product-atom-active-dims must be >= 0')
    if args.semantic_atom_scale <= 0.0:
        raise ValueError('--semantic-atom-scale must be positive')
    if not 0 <= args.semantic_atom_source <= 255:
        raise ValueError('--semantic-atom-source must be in [0, 255]')
    if args.compiler_checkpoint is not None and not args.compiler_checkpoint.exists():
        raise FileNotFoundError(args.compiler_checkpoint)


def main() -> int:
    args = parse_args()
    validate_args(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = read_existing_ids(args.output) if args.resume else set()
    encoder = M549UUnifiedEncoder.from_args(args)
    open_mode = 'a' if args.resume else 'w'
    written = 0
    skipped = 0
    last_report = 0
    started_at = time.monotonic()

    with args.output.open(open_mode, encoding='utf-8') as output:
        batch: list[dict[str, Any]] = []
        for line_no, row in enumerate(iter_jsonl(args.input), start=1):
            if line_no < args.line_start:
                continue
            if args.line_end and line_no > args.line_end:
                break
            row_id = str(row[args.id_field])
            if row_id in existing_ids:
                skipped += 1
                continue
            batch.append(row)
            if len(batch) < args.batch_size:
                continue
            written += encode_batch(
                args=args,
                batch=batch,
                encoder=encoder,
                output=output,
            )
            if written - last_report >= max(1, args.progress_every):
                elapsed = max(time.monotonic() - started_at, 1.0e-9)
                log(
                    f'encoded {written} skipped {skipped} '
                    f'elapsed_s {elapsed:.1f} rows_per_s {written / elapsed:.2f}',
                )
                last_report = written
            batch = []
        if batch:
            written += encode_batch(
                args=args,
                batch=batch,
                encoder=encoder,
                output=output,
            )

    elapsed = max(time.monotonic() - started_at, 1.0e-9)
    print(
        json.dumps(
            {
                'elapsed_s': round(elapsed, 3),
                'encoded': written,
                'line_end': args.line_end,
                'line_start': args.line_start,
                'output': str(args.output),
                'rows_per_s': round(written / elapsed, 3),
                'skipped': skipped,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
