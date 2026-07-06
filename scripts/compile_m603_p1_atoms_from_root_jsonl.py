#!/usr/bin/env python3
"""Compile precomputed dense-root JSONL rows into M603/P1 product atoms.

This is the local engineering bridge for official roots that already contain
an ``embedding`` field.  It intentionally reuses the validated M549U compiler
and product-atom convention instead of re-running the text encoder or creating
a separate evaluator.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable, TextIO

import numpy as np

from research_sae_m549u_encode_jsonl import (
    M549_TAIL_GAMMA,
    M549_TAIL_IDENTITY_DIMS,
    active_indices_and_values,
    apply_trained_compiler,
    l2_normalize,
    load_trained_compiler,
    m549_tail_support_target,
    read_existing_ids,
    signed_coordinate_product_atoms,
    truncate_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compile precomputed dense roots into P1 atom JSONL.',
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root-field', default='embedding')
    parser.add_argument('--id-field', default='id')
    parser.add_argument('--text-field', default='text')
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--line-start', type=int, default=1)
    parser.add_argument('--line-end', type=int, default=0)
    parser.add_argument(
        '--support-mode',
        choices=('auto', 'root_identity', 'tail_power_static', 'trained_checkpoint'),
        default='auto',
        help=(
            'Support-vector source. auto preserves historical behavior: use '
            'a trained compiler when --compiler-checkpoint is set, otherwise '
            'use the static M549U tail-power transform.'
        ),
    )
    parser.add_argument('--compiler-checkpoint', type=Path)
    parser.add_argument('--compiler-device', default='cpu')
    parser.add_argument(
        '--compiler-projection-side',
        choices=('doc', 'query'),
        default='doc',
        help=(
            'Projection side for DreamLite-style trained checkpoints. '
            'Historical M549U compiler checkpoints ignore this option.'
        ),
    )
    parser.add_argument('--compiler-name', default='m549u_active_locked')
    parser.add_argument(
        '--tail-identity-dims',
        type=int,
        default=M549_TAIL_IDENTITY_DIMS,
    )
    parser.add_argument('--tail-gamma', type=float, default=M549_TAIL_GAMMA)
    parser.add_argument('--product-atom-active-dims', type=int, default=128)
    parser.add_argument(
        '--atom-emission-mode',
        choices=('matched_sign_positive', 'signed_dot_query_dual'),
        default='matched_sign_positive',
        help=(
            'matched_sign_positive preserves historical nonnegative '
            'evidence atoms. signed_dot_query_dual emits both signs per '
            'active query coordinate so native postings match sparse signed '
            'dot against matched-sign document atoms.'
        ),
    )
    parser.add_argument('--atom-namespace', default='m549u_signed_coordinate_v1')
    parser.add_argument('--semantic-atom-scale', type=float, default=1.0)
    parser.add_argument('--semantic-atom-source', type=int, default=1)
    parser.add_argument('--semantic-source-name', default='m549u_semantic')
    parser.add_argument('--max-text-chars', type=int, default=6000)
    parser.add_argument('--include-root', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--progress-every', type=int, default=1000)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m603-root-atoms] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def validate_args(args: argparse.Namespace) -> None:
    if args.line_start < 1:
        raise ValueError('--line-start must be >= 1')
    if args.line_end and args.line_end < args.line_start:
        raise ValueError('--line-end must be 0 or >= --line-start')
    if args.batch_size <= 0:
        raise ValueError('--batch-size must be positive')
    if args.tail_identity_dims < 0:
        raise ValueError('--tail-identity-dims must be >= 0')
    if args.tail_gamma <= 0.0:
        raise ValueError('--tail-gamma must be positive')
    if args.product_atom_active_dims <= 0:
        raise ValueError('--product-atom-active-dims must be positive')
    if args.semantic_atom_scale <= 0.0:
        raise ValueError('--semantic-atom-scale must be positive')
    if not 0 <= args.semantic_atom_source <= 255:
        raise ValueError('--semantic-atom-source must be in [0, 255]')
    if args.support_mode == 'root_identity' and args.compiler_checkpoint is not None:
        raise ValueError('--support-mode root_identity cannot use a compiler')
    if (
        args.support_mode == 'tail_power_static'
        and args.compiler_checkpoint is not None
    ):
        raise ValueError('--support-mode tail_power_static cannot use a compiler')
    if args.support_mode == 'trained_checkpoint' and args.compiler_checkpoint is None:
        raise ValueError('--support-mode trained_checkpoint requires a compiler')
    if args.compiler_checkpoint is not None and not args.compiler_checkpoint.exists():
        raise FileNotFoundError(args.compiler_checkpoint)


def compiler_bundle(args: argparse.Namespace) -> tuple[Any, dict[str, Any]] | None:
    if args.compiler_checkpoint is None:
        return None
    return load_trained_compiler(
        args.compiler_checkpoint,
        device_name=args.compiler_device,
        projection_side=args.compiler_projection_side,
    )


def support_matrix_from_roots(
    roots: list[list[float]],
    *,
    args: argparse.Namespace,
    bundle: tuple[Any, dict[str, Any]] | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    root_matrix = l2_normalize(np.asarray(roots, dtype=np.float32))
    if args.support_mode == 'auto':
        support_mode = 'trained_checkpoint' if bundle is not None else 'tail_power_static'
    else:
        support_mode = args.support_mode

    if support_mode == 'root_identity':
        support = root_matrix.copy()
        compiler_config = {
            'checkpoint': None,
            'input_root_field': args.root_field,
            'mode': 'root_identity_from_precomputed_root',
            'root_normalized': True,
            'tail_gamma': None,
            'tail_identity_dims': root_matrix.shape[1],
            'transform': 'root_identity',
        }
    elif support_mode == 'tail_power_static':
        support = m549_tail_support_target(
            root_matrix,
            tail_gamma=args.tail_gamma,
            tail_identity_dims=args.tail_identity_dims,
        )
        compiler_config: dict[str, Any] = {
            'checkpoint': None,
            'input_root_field': args.root_field,
            'mode': 'tail_power_static_from_precomputed_root',
            'root_normalized': True,
            'tail_gamma': args.tail_gamma,
            'tail_identity_dims': args.tail_identity_dims,
            'transform': f'tail:{args.tail_identity_dims}:{args.tail_gamma}',
        }
    else:
        if bundle is None:
            raise ValueError('trained support mode requires a compiler bundle')
        compiler, checkpoint = bundle
        support = apply_trained_compiler(
            root_matrix,
            batch_size=args.batch_size,
            compiler=compiler,
            device_name=args.compiler_device,
        )
        compiler_config = {
            'checkpoint': str(args.compiler_checkpoint),
            'config': dict(checkpoint.get('config') or {}),
            'input_root_field': args.root_field,
            'mode': 'trained_checkpoint_from_precomputed_root',
            'projection_side': args.compiler_projection_side,
            'root_normalized': True,
            'tail_gamma': args.tail_gamma,
            'tail_identity_dims': args.tail_identity_dims,
            'transform': f'trained:{args.compiler_checkpoint}',
        }
    return root_matrix, support, compiler_config


def row_root(row: dict[str, Any], *, args: argparse.Namespace) -> list[float]:
    root = row.get(args.root_field)
    if not isinstance(root, list) or not root:
        row_id = row.get(args.id_field, '<missing-id>')
        raise ValueError(f'{row_id}: missing non-empty {args.root_field}')
    return [float(value) for value in root]


def signed_dot_query_dual_atoms(
    vector: np.ndarray,
    *,
    active_dims: int,
    scale: float,
    source: int,
) -> tuple[list[int], list[float], list[int]]:
    """Emit query atoms that make matched postings compute signed dot."""

    indices, values = active_indices_and_values(vector, active_dims)
    atom_ids: list[int] = []
    atom_weights: list[float] = []
    atom_sources: list[int] = []
    for index, value in zip(indices, values, strict=True):
        value = float(value)
        if value == 0.0 or not np.isfinite(value):
            continue
        dim = int(index)
        magnitude = abs(value) * scale
        if value > 0.0:
            signed_pairs = (
                (2 * dim, magnitude),
                (2 * dim + 1, -magnitude),
            )
        else:
            signed_pairs = (
                (2 * dim, -magnitude),
                (2 * dim + 1, magnitude),
            )
        for atom_id, atom_weight in signed_pairs:
            atom_ids.append(atom_id)
            atom_weights.append(float(atom_weight))
            atom_sources.append(source)
    return atom_ids, atom_weights, atom_sources


def emit_product_atoms(
    vector: np.ndarray,
    *,
    args: argparse.Namespace,
) -> tuple[list[int], list[float], list[int]]:
    if args.atom_emission_mode == 'matched_sign_positive':
        return signed_coordinate_product_atoms(
            vector,
            active_dims=args.product_atom_active_dims,
            scale=args.semantic_atom_scale,
            source=args.semantic_atom_source,
        )
    if args.atom_emission_mode == 'signed_dot_query_dual':
        return signed_dot_query_dual_atoms(
            vector,
            active_dims=args.product_atom_active_dims,
            scale=args.semantic_atom_scale,
            source=args.semantic_atom_source,
        )
    raise ValueError(f'unknown atom emission mode: {args.atom_emission_mode}')


def write_batch(
    *,
    args: argparse.Namespace,
    batch: list[dict[str, Any]],
    bundle: tuple[Any, dict[str, Any]] | None,
    output: TextIO,
) -> int:
    roots = [row_root(row, args=args) for row in batch]
    root_matrix, support_matrix, compiler_config = support_matrix_from_roots(
        roots,
        args=args,
        bundle=bundle,
    )
    for row, root_vector, support_vector in zip(
        batch,
        root_matrix,
        support_matrix,
        strict=True,
    ):
        metadata = row.get('metadata') or {}
        if not isinstance(metadata, dict):
            metadata = {}
        text = truncate_text(str(row.get(args.text_field) or ''), args.max_text_chars)
        atom_ids, atom_weights, atom_sources = emit_product_atoms(
            support_vector,
            args=args,
        )
        payload: dict[str, Any] = {
            'atom_ids': atom_ids,
            'atom_impacts': atom_weights,
            'atom_metadata': {
                'active_dims': args.product_atom_active_dims,
                'atom_id_convention': 'signed_coordinate_v1',
                'namespace': args.atom_namespace,
                'negative_atom_id': '2 * dim + 1',
                'emission_mode': args.atom_emission_mode,
                'positive_atom_id': '2 * dim',
                'semantic_atom_scale': args.semantic_atom_scale,
                'semantic_atom_source': args.semantic_atom_source,
                'source_name': args.semantic_source_name,
            },
            'atom_sources': atom_sources,
            'atom_weights': atom_weights,
            'embedding': support_vector.astype(float).tolist(),
            'id': str(row[args.id_field]),
            'metadata': {
                **metadata,
                'm549u': {
                    'active_dims': 0,
                    'compiler': compiler_config,
                    'compiler_name': args.compiler_name,
                    'max_text_chars': args.max_text_chars,
                    'root_source': 'precomputed_jsonl_embedding',
                    'tail_gamma': args.tail_gamma,
                    'tail_identity_dims': args.tail_identity_dims,
                    'support_mode': compiler_config['mode'],
                    'transform': compiler_config['transform'],
                },
            },
            'text': text,
        }
        if args.include_root:
            payload['root_embedding'] = root_vector.astype(float).tolist()
        output.write(json.dumps(payload, sort_keys=True) + '\n')
    return len(batch)


def main() -> int:
    args = parse_args()
    validate_args(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = read_existing_ids(args.output) if args.resume else set()
    bundle = compiler_bundle(args)
    if bundle is not None:
        log(f'loaded compiler checkpoint {args.compiler_checkpoint}')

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
            written += write_batch(
                args=args,
                batch=batch,
                bundle=bundle,
                output=output,
            )
            if written - last_report >= max(1, args.progress_every):
                elapsed = max(time.monotonic() - started_at, 1.0e-9)
                log(
                    f'compiled {written} skipped {skipped} '
                    f'elapsed_s {elapsed:.1f} rows_per_s {written / elapsed:.2f}',
                )
                last_report = written
            batch = []
        if batch:
            written += write_batch(
                args=args,
                batch=batch,
                bundle=bundle,
                output=output,
            )

    elapsed = max(time.monotonic() - started_at, 1.0e-9)
    print(
        json.dumps(
            {
                'compiled': written,
                'elapsed_s': round(elapsed, 3),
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
