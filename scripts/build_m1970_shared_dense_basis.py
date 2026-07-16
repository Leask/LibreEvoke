#!/usr/bin/env python3
"""Build one qrels-free PCA basis from multiple dense document corpora."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from research_sae_m1970_compact_dense_cascade_oracle import (
    l2_normalize,
    load_embeddings,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a shared M1970 compact dense projection basis.',
    )
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='fiqa,nfcorpus,scifact,arguana,scidocs',
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--dimensions', type=int, default=1024)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[M1970-basis] {message}', flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(requested: str) -> str:
    import torch

    if requested == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return requested


def accumulate_covariance(
    data_root: Path,
    datasets: tuple[str, ...],
    *,
    device: str,
) -> tuple[Any, list[dict[str, Any]]]:
    import torch

    covariance: Any | None = None
    inputs: list[dict[str, Any]] = []
    for dataset in datasets:
        path = data_root / dataset / 'documents.jsonl'
        if not path.is_file():
            raise FileNotFoundError(path)
        log(f'loading {dataset}: {path}')
        rows = load_embeddings(path, include_texts=False)
        documents = l2_normalize(rows.vectors)
        tensor = torch.from_numpy(documents).to(device)
        contribution = tensor.transpose(0, 1) @ tensor
        covariance = (
            contribution
            if covariance is None
            else covariance + contribution
        )
        inputs.append(
            {
                'dataset': dataset,
                'documents': len(rows.ids),
                'path': str(path),
                'sha256': sha256_file(path),
                'size': path.stat().st_size,
            },
        )
        del tensor, contribution, documents, rows
    if covariance is None:
        raise ValueError('no datasets selected')
    return covariance, inputs


def build_basis(
    covariance: Any,
    *,
    dimensions: int,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    dimensions = min(int(dimensions), int(eigenvectors.shape[1]))
    return (
        eigenvectors[:, :dimensions].detach().cpu().numpy().astype(np.float32),
        eigenvalues.detach().cpu().numpy().astype(np.float64),
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    datasets = tuple(
        value.strip()
        for value in args.datasets.split(',')
        if value.strip()
    )
    if not datasets or args.dimensions <= 0:
        raise ValueError('datasets and dimensions must be non-empty')
    if args.output.exists() or args.manifest.exists():
        raise FileExistsError('shared basis output already exists')
    device = resolve_device(args.device)
    covariance, inputs = accumulate_covariance(
        args.data_root,
        datasets,
        device=device,
    )
    basis, eigenvalues = build_basis(
        covariance,
        dimensions=args.dimensions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        basis=basis,
        eigenvalues=eigenvalues,
    )
    energy = np.cumsum(np.maximum(eigenvalues, 0.0))
    energy /= max(float(energy[-1]), 1.0e-12)
    manifest = {
        'schema': 'm1970_shared_dense_basis_v1',
        'supervision': 'document_embeddings_only_no_qrels',
        'device': device,
        'datasets': list(datasets),
        'documents': sum(int(row['documents']) for row in inputs),
        'embedding_dimensions': int(covariance.shape[0]),
        'basis_dimensions': int(basis.shape[1]),
        'explained_energy': {
            str(value): float(energy[value - 1])
            for value in (256, 384, 512, 640, 768, 1024)
            if value <= len(energy)
        },
        'inputs': inputs,
        'output': {
            'path': str(args.output),
            'sha256': sha256_file(args.output),
            'size': args.output.stat().st_size,
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return manifest


def main() -> None:
    payload = run(parse_args())
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
