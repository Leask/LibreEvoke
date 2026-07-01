#!/usr/bin/env python3
"""M364 dense-only sparse autoencoder with dense-overlap gate.

This script is the next step after M363. It still ignores BM25, qrels, scorer
features, and admission objectives. The goal is to train sparse atom codes that
preserve the dense score surface, then select the best checkpoint by exact dense
top-k overlap rather than final epoch loss.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from research_sae_common import ensure_dir, write_json
from research_sae_m361_dense_knn_canary import (
    DEFAULT_M80_DIR,
    as_matrix,
    choose_device,
    choose_embedding_dim,
    count_embedding_dimensions,
    parse_embedding_rows,
    stable_sample,
    stringify_counts,
)
from research_sae_m362_dense_loss_redesign import (
    SparseProjector,
    batch_tensors,
    batches,
    build_rows,
    candidate_eval,
    cosine_scores,
    exact_overlap_eval,
    listwise_kl,
    pairwise_loss,
)


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m364-dense-autoencoder-gate')
DEFAULT_VARIANTS = [
    'recon:1.0,0.0,0.0,0.0,0.0,0.0',
    'recon_gram001:1.0,0.001,0.0,0.0,0.0,0.0',
    'recon_gram005:1.0,0.005,0.0,0.0,0.0,0.0',
    'recon_gram001_score01:1.0,0.001,0.01,0.0,0.0,0.0',
    'recon_gram001_coh:1.0,0.001,0.0,0.0,0.0001,0.0',
]


@dataclass(frozen=True)
class Variant:
    name: str
    reconstruction_weight: float
    gram_weight: float
    score_mse_weight: float
    kl_weight: float
    coherence_weight: float
    l1_weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M364 dense-only sparse autoencoder gate.',
    )
    parser.add_argument('--m80-dir', type=Path, default=DEFAULT_M80_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--variant', action='append', default=[])
    parser.add_argument('--max-docs', type=int, default=4096)
    parser.add_argument('--max-queries', type=int, default=128)
    parser.add_argument('--embedding-dim', type=int, default=0)
    parser.add_argument('--teacher-top-k', type=int, default=64)
    parser.add_argument('--hard-negative-k', type=int, default=64)
    parser.add_argument('--random-negative-k', type=int, default=64)
    parser.add_argument('--top-positive-k', type=int, default=10)
    parser.add_argument('--latent-dims', type=int, default=2048)
    parser.add_argument('--active-dims', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-rows', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--eval-batch-size', type=int, default=1024)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--seed', type=int, default=364)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def parse_variant(raw: str) -> Variant:
    name, sep, values = raw.partition(':')
    if not sep:
        raise ValueError(f'invalid variant: {raw}')
    parts = [float(value) for value in values.split(',')]
    if len(parts) != 6:
        raise ValueError(f'variant needs six weights: {raw}')
    return Variant(name, *parts)


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    payload = {}
    for key, value in vars(args).items():
        payload[key] = str(value) if isinstance(value, Path) else value
    return payload


def gram_preservation_loss(raw: torch.Tensor, encoded: torch.Tensor) -> torch.Tensor:
    raw_norm = F.normalize(raw, p=2, dim=1)
    encoded_norm = F.normalize(encoded, p=2, dim=1)
    raw_gram = raw_norm @ raw_norm.T
    encoded_gram = encoded_norm @ encoded_norm.T
    return F.mse_loss(encoded_gram, raw_gram)


def decoder_coherence_loss(model: SparseProjector) -> torch.Tensor:
    atoms = model.decoder.weight.T
    atoms = F.normalize(atoms, p=2, dim=1)
    gram = atoms @ atoms.T
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    off_diag = gram - eye
    return off_diag.square().mean()


def best_key(metrics: dict[str, float]) -> tuple[float, float, float]:
    return (
        float(metrics.get('exact_top10_overlap', 0.0)),
        float(metrics.get('exact_top20_overlap', 0.0)),
        float(metrics.get('exact_top100_overlap', 0.0)),
    )


def clone_state_dict(model: SparseProjector) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def save_checkpoint(
    path: Path,
    *,
    model: SparseProjector,
    variant: Variant,
    args: argparse.Namespace,
    embedding_dim: int,
    best_record: dict[str, Any],
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            'schema': 'ii42.m364.dense_autoencoder_gate.checkpoint.v1',
            'variant': variant.__dict__,
            'arguments': serializable_args(args),
            'input_dim': int(embedding_dim),
            'latent_dims': int(args.latent_dims),
            'active_dims': int(args.active_dims),
            'state_dict': model.state_dict(),
            'best_record': best_record,
        },
        path,
    )


def train_variant(
    variant: Variant,
    *,
    rows: list[dict[str, Any]],
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    embedding_dim: int,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    train_rows = [row for row in rows if str(row.get('split')) == 'train']
    eval_rows = [row for row in rows if str(row.get('split')) != 'train']
    if not train_rows:
        train_rows = list(rows)
    if not eval_rows:
        eval_rows = train_rows
    eval_query_indices = sorted({int(row['query_index']) for row in eval_rows})
    model = SparseProjector(
        input_dim=query_matrix.shape[-1],
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    rng = random.Random(args.seed)
    history = []
    best_record: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_score = (-1.0, -1.0, -1.0)
    for epoch in range(args.epochs):
        shuffled = list(train_rows)
        rng.shuffle(shuffled)
        losses: dict[str, list[float]] = defaultdict(list)
        model.train()
        for batch in batches(shuffled, args.batch_rows):
            tensors = batch_tensors(
                batch,
                query_matrix=query_matrix,
                doc_matrix=doc_matrix,
                device=device,
            )
            queries = tensors['queries']
            docs = tensors['docs']
            flat_docs = docs.reshape(-1, docs.shape[-1])
            raw = torch.cat([queries, flat_docs], dim=0)
            encoded = model.encode(raw, mode='hard')
            q_enc = encoded[:queries.shape[0]]
            d_enc = encoded[queries.shape[0]:].reshape(
                docs.shape[0],
                docs.shape[1],
                -1,
            )
            scores = cosine_scores(q_enc, d_enc)
            recon = model.reconstruct(encoded)
            recon_loss = F.mse_loss(recon, raw)
            gram_loss = gram_preservation_loss(raw, encoded)
            score_mse_loss = F.mse_loss(scores, tensors['teacher'])
            kl_loss = listwise_kl(
                scores,
                tensors['teacher'],
                student_temperature=args.student_temperature,
                teacher_temperature=args.teacher_temperature,
            )
            coherence_loss = torch.zeros((), dtype=scores.dtype, device=device)
            if variant.coherence_weight > 0.0:
                coherence_loss = decoder_coherence_loss(model)
            l1_loss = encoded.abs().mean()
            loss = (
                variant.reconstruction_weight * recon_loss
                + variant.gram_weight * gram_loss
                + variant.score_mse_weight * score_mse_loss
                + variant.kl_weight * kl_loss
                + variant.coherence_weight * coherence_loss
                + variant.l1_weight * l1_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses['loss'].append(float(loss.detach().cpu()))
            losses['reconstruction'].append(float(recon_loss.detach().cpu()))
            losses['gram'].append(float(gram_loss.detach().cpu()))
            losses['score_mse'].append(float(score_mse_loss.detach().cpu()))
            losses['kl'].append(float(kl_loss.detach().cpu()))
            losses['coherence'].append(float(coherence_loss.detach().cpu()))
            losses['l1'].append(float(l1_loss.detach().cpu()))
        should_eval = (
            epoch == 0
            or epoch + 1 == args.epochs
            or (epoch + 1) % args.eval_every == 0
        )
        if not should_eval:
            continue
        exact_metrics = exact_overlap_eval(
            model,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            eval_query_indices=eval_query_indices,
            device=device,
            batch_size=args.eval_batch_size,
        )
        candidate_metrics = candidate_eval(
            model,
            eval_rows,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            device=device,
            batch_size=args.batch_rows,
        )
        record = {
            'epoch': epoch + 1,
            'train': {
                key: float(np.mean(items)) if items else 0.0
                for key, items in losses.items()
            },
            'exact_eval': exact_metrics,
            'candidate_eval': candidate_metrics,
        }
        history.append(record)
        score = best_key(exact_metrics)
        if score > best_score:
            best_score = score
            best_record = copy.deepcopy(record)
            best_state = clone_state_dict(model)
        print(
            '[m364] '
            f'{variant.name} epoch={epoch + 1} '
            f"loss={record['train']['loss']:.6f} "
            f"exact_o10={exact_metrics['exact_top10_overlap']:.4f} "
            f"best_o10={best_score[0]:.4f}",
            flush=True,
        )
    if best_state is None or best_record is None:
        raise RuntimeError(f'no eval record for variant {variant.name}')
    model.load_state_dict(best_state)
    checkpoint_path = output_dir / f'{variant.name}_best.pt'
    save_checkpoint(
        checkpoint_path,
        model=model,
        variant=variant,
        args=args,
        embedding_dim=embedding_dim,
        best_record=best_record,
    )
    return {
        'variant': variant.__dict__,
        'train_rows': len(train_rows),
        'eval_rows': len(eval_rows),
        'history': history,
        'best': best_record,
        'best_checkpoint': str(checkpoint_path),
        'final': history[-1],
    }


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# II-42 M364 Dense Autoencoder Gate Report',
        '',
        'M364 keeps the experiment dense-only: no BM25, no qrels, no scorer, '
        'and no admission objective. It adds a dense code-space Gram '
        'preservation auxiliary loss and selects the best checkpoint by exact '
        'dense top-k overlap.',
        '',
        '## Setup',
        '',
        f"- M80 dir: `{payload['inputs']['m80_dir']}`",
        f"- Docs / queries: {payload['docs']} / {payload['queries']}",
        f"- Latent / active dims: {payload['arguments']['latent_dims']} / "
        f"{payload['arguments']['active_dims']}",
        f"- Epochs: {payload['arguments']['epochs']}",
        f"- Device: `{payload['device']}`",
        '',
        '## Best Checkpoints',
        '',
        '| Variant | Best epoch | Exact O@10 | Exact O@20 | Exact O@100 | '
        'Candidate O@10 | NDCG tax | Checkpoint |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for result in payload['results']:
        best = result['best']
        exact = best['exact_eval']
        cand = best['candidate_eval']
        checkpoint = Path(result['best_checkpoint']).name
        lines.append(
            f"| `{result['variant']['name']}` | {best['epoch']} | "
            f"{exact['exact_top10_overlap']:.4f} | "
            f"{exact['exact_top20_overlap']:.4f} | "
            f"{exact['exact_top100_overlap']:.4f} | "
            f"{cand['candidate_top10_overlap']:.4f} | "
            f"{cand['candidate_ndcg_tax']:+.4f} | `{checkpoint}` |",
        )
    lines.extend([
        '',
        '## Decision Rule',
        '',
        'Promote only if best Exact O@10 reaches 0.85 and Exact O@100 reaches '
        '0.72 on this local dense-only gate. Otherwise, continue improving the '
        'dense representation objective before adding text distillation or '
        'supervised qrel contrastive training.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output_dir = args.output_dir
    ensure_dir(output_dir)
    device = choose_device(args.device)
    sample_rng = random.Random(args.seed)
    variants = [
        parse_variant(raw)
        for raw in (args.variant or DEFAULT_VARIANTS)
    ]
    doc_counts = count_embedding_dimensions(args.m80_dir / 'documents.jsonl')
    query_counts = count_embedding_dimensions(args.m80_dir / 'queries.jsonl')
    embedding_dim = choose_embedding_dim(
        doc_counts,
        query_counts,
        args.embedding_dim,
    )
    docs = stable_sample(
        parse_embedding_rows(
            args.m80_dir / 'documents.jsonl',
            embedding_dim=embedding_dim,
        ),
        limit=args.max_docs,
        rng=sample_rng,
    )
    queries = stable_sample(
        parse_embedding_rows(
            args.m80_dir / 'queries.jsonl',
            embedding_dim=embedding_dim,
        ),
        limit=args.max_queries,
        rng=sample_rng,
    )
    if not docs or not queries:
        raise ValueError('documents and queries must both be non-empty')
    doc_matrix = as_matrix(docs)
    query_matrix = as_matrix(queries)
    rows = build_rows(
        query_matrix,
        doc_matrix,
        [row.split for row in queries],
        [row.source_family for row in queries],
        teacher_top_k=args.teacher_top_k,
        hard_negative_k=args.hard_negative_k,
        random_negative_k=args.random_negative_k,
        top_positive_k=args.top_positive_k,
        seed=args.seed,
    )
    started_at = time.time()
    results = [
        train_variant(
            variant,
            rows=rows,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            embedding_dim=embedding_dim,
            args=args,
            device=device,
            output_dir=output_dir,
        )
        for variant in variants
    ]
    payload = {
        'schema': 'ii42.m364.dense_autoencoder_gate.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.time() - started_at,
        'inputs': {'m80_dir': str(args.m80_dir)},
        'arguments': serializable_args(args),
        'device': str(device),
        'docs': len(docs),
        'queries': len(queries),
        'dimension_filter': {
            'embedding_dim': embedding_dim,
            'document_dimensions': stringify_counts(doc_counts),
            'query_dimensions': stringify_counts(query_counts),
        },
        'results': results,
    }
    json_path = output_dir / 'm364_dense_autoencoder_gate.json'
    report_path = output_dir / 'm364_dense_autoencoder_gate.md'
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m364] wrote {json_path}', flush=True)
    print(f'[m364] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
