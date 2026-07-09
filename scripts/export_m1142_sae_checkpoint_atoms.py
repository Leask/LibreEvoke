#!/usr/bin/env python3
"""Export TopKTokenSAE checkpoint outputs as II-42 product atom JSONL.

This is the materialization bridge required before M1129/M1137-style trained
posting checkpoints can be evaluated through the native DB/plugin path.  It
does not train or rerank; it only runs the frozen text encoder and frozen SAE
checkpoint, then writes atom rows accepted by load_p1_atom_jsonl_to_pg.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, TextIO

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m1020_token_hidden_posting_sae import TopKTokenSAE
from research_sae_m1020_token_hidden_posting_sae import load_hf_model
from research_sae_m1020_token_hidden_posting_sae import pool_text_atoms
from research_sae_m1020_token_hidden_posting_sae import resolve_device
from research_sae_m1020_token_hidden_posting_sae import text_of


DEFAULT_SOURCE = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export trained token-SAE checkpoint atoms as JSONL.',
    )
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('doc', 'query'), required=True)
    parser.add_argument('--model-id', default='')
    parser.add_argument('--device', default='mps')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--hidden-batch-size', type=int, default=0)
    parser.add_argument('--max-length', type=int, default=0)
    parser.add_argument('--post-active-k', type=int, default=0)
    parser.add_argument('--id-field', default='id')
    parser.add_argument('--line-start', type=int, default=1)
    parser.add_argument('--line-end', type=int, default=0)
    parser.add_argument('--atom-namespace', default='token_hidden_sae_v1')
    parser.add_argument('--semantic-atom-source', type=int, default=DEFAULT_SOURCE)
    parser.add_argument('--semantic-atom-scale', type=float, default=1.0)
    parser.add_argument('--semantic-source-name', default='token_hidden_sae')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--progress-every', type=int, default=1000)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1142-sae-atom-export] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def read_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for row in iter_jsonl(path):
        row_id = row.get('id')
        if row_id is not None:
            ids.add(str(row_id))
    return ids


def validate_args(args: argparse.Namespace) -> None:
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if args.line_start < 1:
        raise ValueError('--line-start must be >= 1')
    if args.line_end and args.line_end < args.line_start:
        raise ValueError('--line-end must be 0 or >= --line-start')
    if args.batch_size <= 0:
        raise ValueError('--batch-size must be positive')
    if args.semantic_atom_source < 0 or args.semantic_atom_source > 255:
        raise ValueError('--semantic-atom-source must be in [0, 255]')
    if args.semantic_atom_scale <= 0.0:
        raise ValueError('--semantic-atom-scale must be positive')


def checkpoint_config(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f'checkpoint is not a dict: {path}')
    required = {'input_dim', 'latent_dims', 'active_k', 'state_dict'}
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f'checkpoint missing keys {missing}: {path}')
    return payload


def load_sae(payload: Mapping[str, Any], device: torch.device) -> TopKTokenSAE:
    sae = TopKTokenSAE(
        input_dim=int(payload['input_dim']),
        latent_dims=int(payload['latent_dims']),
        active_k=int(payload['active_k']),
    )
    sae.load_state_dict(payload['state_dict'])
    sae.to(device)
    sae.eval()
    return sae


def effective_config(
    args: argparse.Namespace,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    config = dict(payload.get('config') or {})
    return {
        'hidden_batch_size': int(
            args.hidden_batch_size or config.get('hidden_batch_size') or 16,
        ),
        'max_length': int(args.max_length or config.get('max_length') or 256),
        'model_id': str(
            args.model_id
            or config.get('model_id')
            or 'perplexity-ai/pplx-embed-v1-0.6B'
        ),
        'post_active_k': int(
            args.post_active_k
            or config.get(f'{args.split}_post_active_k')
            or config.get('doc_post_active_k')
            or 96
        ),
    }


def row_id(row: Mapping[str, Any], id_field: str) -> str:
    value = row.get(id_field)
    if value is None:
        value = row.get('doc_id') or row.get('_id')
    if value is None:
        raise ValueError(f'row is missing id field {id_field!r}')
    return str(value)


def write_rows(
    *,
    args: argparse.Namespace,
    checkpoint_payload: Mapping[str, Any],
    config: Mapping[str, Any],
    output: TextIO,
    rows: list[dict[str, Any]],
    sae: TopKTokenSAE,
    tokenizer: Any,
    hf_model: Any,
    device: torch.device,
) -> int:
    texts = [text_of(row) for row in rows]
    vectors = pool_text_atoms(
        texts,
        tokenizer=tokenizer,
        hf_model=hf_model,
        sae=sae,
        device=device,
        hidden_batch_size=int(config['hidden_batch_size']),
        max_length=int(config['max_length']),
        post_active_k=int(config['post_active_k']),
    )
    for row, vector in zip(rows, vectors, strict=True):
        atom_ids = [int(atom_id) for atom_id, _weight in vector]
        atom_impacts = [
            float(weight) * args.semantic_atom_scale
            for _atom_id, weight in vector
        ]
        atom_sources = [args.semantic_atom_source for _atom_id in atom_ids]
        metadata = row.get('metadata') or {}
        if not isinstance(metadata, dict):
            metadata = {'raw_metadata': metadata}
        payload = {
            'atom_ids': atom_ids,
            'atom_impacts': atom_impacts,
            'atom_metadata': {
                'active_k': int(checkpoint_payload['active_k']),
                'atom_id_convention': 'token_hidden_sae_latent_v1',
                'latent_dims': int(checkpoint_payload['latent_dims']),
                'namespace': args.atom_namespace,
                'post_active_k': int(config['post_active_k']),
                'semantic_atom_scale': args.semantic_atom_scale,
                'semantic_atom_source': args.semantic_atom_source,
                'source_name': args.semantic_source_name,
            },
            'atom_sources': atom_sources,
            'atom_weights': atom_impacts,
            'id': row_id(row, args.id_field),
            'metadata': {
                **metadata,
                'm1142_sae_export': {
                    'checkpoint': str(args.checkpoint),
                    'checkpoint_config': dict(
                        checkpoint_payload.get('config') or {},
                    ),
                    'input': str(args.input),
                    'max_length': int(config['max_length']),
                    'model_id': str(config['model_id']),
                    'post_active_k': int(config['post_active_k']),
                    'split': args.split,
                },
            },
            'text': text_of(row),
        }
        output.write(json.dumps(payload, sort_keys=True) + '\n')
    return len(rows)


def main() -> int:
    args = parse_args()
    validate_args(args)
    checkpoint_payload = checkpoint_config(args.checkpoint)
    config = effective_config(args, checkpoint_payload)
    device = resolve_device(args.device)
    log(f'loading model={config["model_id"]} device={device}')
    model_args = argparse.Namespace(
        model_id=config['model_id'],
        trust_remote_code=args.trust_remote_code,
    )
    tokenizer, hf_model = load_hf_model(model_args, device)
    sae = load_sae(checkpoint_payload, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = read_existing_ids(args.output) if args.resume else set()
    mode = 'a' if args.resume else 'w'
    written = 0
    skipped = 0
    last_report = 0
    started = time.monotonic()
    with args.output.open(mode, encoding='utf-8') as output:
        batch: list[dict[str, Any]] = []
        for line_no, row in enumerate(iter_jsonl(args.input), start=1):
            if line_no < args.line_start:
                continue
            if args.line_end and line_no > args.line_end:
                break
            if row_id(row, args.id_field) in existing_ids:
                skipped += 1
                continue
            batch.append(row)
            if len(batch) < args.batch_size:
                continue
            written += write_rows(
                args=args,
                checkpoint_payload=checkpoint_payload,
                config=config,
                output=output,
                rows=batch,
                sae=sae,
                tokenizer=tokenizer,
                hf_model=hf_model,
                device=device,
            )
            batch = []
            if written - last_report >= max(1, args.progress_every):
                elapsed = max(time.monotonic() - started, 1.0e-9)
                log(f'written={written} skipped={skipped} rows/s={written / elapsed:.2f}')
                last_report = written
        if batch:
            written += write_rows(
                args=args,
                checkpoint_payload=checkpoint_payload,
                config=config,
                output=output,
                rows=batch,
                sae=sae,
                tokenizer=tokenizer,
                hf_model=hf_model,
                device=device,
            )
    log(json.dumps({
        'checkpoint': str(args.checkpoint),
        'config': config,
        'output': str(args.output),
        'skipped': skipped,
        'written': written,
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
