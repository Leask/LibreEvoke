#!/usr/bin/env python3
"""M365 dense-only soft-to-hard and projection-head gate.

M365 stays dense-only. It tests two next-step ideas after M364:

1. Train with a straight-through soft TopK path, then evaluate with hard TopK.
2. Add a per-atom scale projection head for sparse scoring while preserving
   posting compatibility.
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
from torch import nn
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
    batch_tensors,
    batches,
    build_rows,
    listwise_kl,
    pairwise_loss,
    rank_metrics,
    top_overlap,
)
from research_sae_m364_dense_autoencoder_gate import (
    best_key,
    gram_preservation_loss,
)


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m365-soft-projection-gate')
DEFAULT_VARIANTS = [
    'hard_recon:hard_relu,plain,1.0,0.0,0.0,0.0,0.0,0.0',
    'st_recon:st_softplus,plain,1.0,0.0,0.0,0.0,0.0,0.0',
    'st_gram001:st_softplus,plain,1.0,0.0,0.0,0.0,0.001,0.0',
    'st_scaled_score01:st_softplus,scaled,1.0,0.01,0.0,0.0,0.0,0.0',
    'hard_scaled_score01:hard_relu,scaled,1.0,0.01,0.0,0.0,0.0,0.0',
]


@dataclass(frozen=True)
class Variant:
    name: str
    train_mode: str
    score_mode: str
    reconstruction_weight: float
    score_mse_weight: float
    kl_weight: float
    pairwise_weight: float
    gram_weight: float
    l1_weight: float


class SoftProjectionProjector(nn.Module):
    def __init__(self, *, input_dim: int, latent_dims: int, active_dims: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dims = int(latent_dims)
        self.active_dims = int(active_dims)
        self.encoder = nn.Linear(self.input_dim, self.latent_dims)
        self.decoder = nn.Linear(self.latent_dims, self.input_dim)
        self.log_scale = nn.Parameter(torch.zeros(self.latent_dims))

    def topk(self, values: torch.Tensor) -> torch.Tensor:
        if self.active_dims <= 0 or self.active_dims >= self.latent_dims:
            return values
        top_values, indices = torch.topk(values, self.active_dims, dim=-1)
        out = torch.zeros_like(values)
        return out.scatter(1, indices, top_values)

    def encode(self, x: torch.Tensor, *, mode: str) -> torch.Tensor:
        raw = self.encoder(x)
        if mode == 'hard_relu':
            return self.topk(F.relu(raw))
        if mode == 'hard_softplus':
            return self.topk(F.softplus(raw))
        if mode == 'softplus':
            return F.softplus(raw)
        if mode == 'st_softplus':
            soft = F.softplus(raw)
            hard = self.topk(soft)
            return hard.detach() - soft.detach() + soft
        raise ValueError(f'invalid train mode: {mode}')

    def eval_mode_for(self, train_mode: str) -> str:
        if train_mode == 'hard_relu':
            return 'hard_relu'
        return 'hard_softplus'

    def scale(self) -> torch.Tensor:
        return torch.exp(self.log_scale.clamp(-4.0, 4.0))

    def code_for_score(
        self,
        encoded: torch.Tensor,
        *,
        score_mode: str,
    ) -> torch.Tensor:
        if score_mode == 'plain':
            return encoded
        if score_mode == 'scaled':
            return encoded * self.scale()
        raise ValueError(f'invalid score mode: {score_mode}')

    def reconstruct(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.decoder(encoded)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M365 dense-only soft/projection gate.',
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
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-rows', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--pairwise-margin', type=float, default=0.05)
    parser.add_argument('--eval-batch-size', type=int, default=1024)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--seed', type=int, default=365)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def parse_variant(raw: str) -> Variant:
    name, sep, values = raw.partition(':')
    if not sep:
        raise ValueError(f'invalid variant: {raw}')
    parts = values.split(',')
    if len(parts) != 8:
        raise ValueError(
            'variant needs mode, score mode, and six weights: '
            f'{raw}',
        )
    train_mode = parts[0]
    score_mode = parts[1]
    if train_mode not in {
        'hard_relu',
        'hard_softplus',
        'softplus',
        'st_softplus',
    }:
        raise ValueError(f'invalid train mode: {train_mode}')
    if score_mode not in {'plain', 'scaled'}:
        raise ValueError(f'invalid score mode: {score_mode}')
    weights = [float(value) for value in parts[2:]]
    return Variant(name, train_mode, score_mode, *weights)


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    payload = {}
    for key, value in vars(args).items():
        payload[key] = str(value) if isinstance(value, Path) else value
    return payload


def score_sparse(
    query: torch.Tensor,
    docs: torch.Tensor,
) -> torch.Tensor:
    query_norm = query.norm(dim=-1).clamp_min(1.0e-12)
    doc_norm = docs.norm(dim=-1).clamp_min(1.0e-12)
    dot = torch.einsum('bd,bnd->bn', query, docs)
    return dot / (query_norm.unsqueeze(1) * doc_norm)


@torch.no_grad()
def encode_matrix(
    model: SoftProjectionProjector,
    matrix: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
    mode: str,
    score_mode: str,
) -> torch.Tensor:
    chunks = []
    for start in range(0, matrix.shape[0], batch_size):
        batch = torch.tensor(
            matrix[start:start + batch_size],
            dtype=torch.float32,
            device=device,
        )
        encoded = model.encode(batch, mode=mode)
        chunks.append(
            model.code_for_score(encoded, score_mode=score_mode).detach().cpu(),
        )
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def exact_overlap_eval(
    model: SoftProjectionProjector,
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    eval_query_indices: list[int],
    device: torch.device,
    batch_size: int,
    train_mode: str,
    score_mode: str,
) -> dict[str, float]:
    model.eval()
    eval_mode = model.eval_mode_for(train_mode)
    doc_sparse = encode_matrix(
        model,
        doc_matrix,
        device=device,
        batch_size=batch_size,
        mode=eval_mode,
        score_mode=score_mode,
    )
    query_sparse = encode_matrix(
        model,
        query_matrix[eval_query_indices],
        device=device,
        batch_size=batch_size,
        mode=eval_mode,
        score_mode=score_mode,
    )
    doc_sparse = F.normalize(doc_sparse, p=2, dim=1)
    query_sparse = F.normalize(query_sparse, p=2, dim=1)
    sparse_scores = query_sparse @ doc_sparse.T
    dense_scores = torch.tensor(
        query_matrix[eval_query_indices] @ doc_matrix.T,
        dtype=torch.float32,
    )
    values: dict[str, list[float]] = defaultdict(list)
    for row in range(sparse_scores.shape[0]):
        values['exact_top10_overlap'].append(
            top_overlap(sparse_scores[row], dense_scores[row], k=10),
        )
        values['exact_top20_overlap'].append(
            top_overlap(sparse_scores[row], dense_scores[row], k=20),
        )
        values['exact_top100_overlap'].append(
            top_overlap(sparse_scores[row], dense_scores[row], k=100),
        )
    return {
        key: float(np.mean(items)) if items else 0.0
        for key, items in values.items()
    }


@torch.no_grad()
def candidate_eval(
    model: SoftProjectionProjector,
    rows: list[dict[str, Any]],
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    device: torch.device,
    batch_size: int,
    train_mode: str,
    score_mode: str,
) -> dict[str, float]:
    model.eval()
    values: dict[str, list[float]] = defaultdict(list)
    eval_mode = model.eval_mode_for(train_mode)
    for batch in batches(rows, batch_size):
        tensors = batch_tensors(
            batch,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            device=device,
        )
        q = model.code_for_score(
            model.encode(tensors['queries'], mode=eval_mode),
            score_mode=score_mode,
        )
        flat_docs = tensors['docs'].reshape(-1, tensors['docs'].shape[-1])
        d = model.code_for_score(
            model.encode(flat_docs, mode=eval_mode),
            score_mode=score_mode,
        ).reshape(tensors['docs'].shape[0], tensors['docs'].shape[1], -1)
        scores = score_sparse(q, d)
        for index in range(scores.shape[0]):
            dense_metrics = rank_metrics(
                tensors['teacher'][index],
                tensors['labels'][index],
            )
            sparse_metrics = rank_metrics(scores[index], tensors['labels'][index])
            values['candidate_top10_overlap'].append(
                top_overlap(scores[index], tensors['teacher'][index], k=10),
            )
            values['candidate_ndcg_at_10'].append(sparse_metrics['ndcg_at_10'])
            values['candidate_recall_at_10'].append(
                sparse_metrics['recall_at_10'],
            )
            values['candidate_mrr'].append(sparse_metrics['mrr'])
            values['candidate_ndcg_tax'].append(
                sparse_metrics['ndcg_at_10'] - dense_metrics['ndcg_at_10'],
            )
    return {
        key: float(np.mean(items)) if items else 0.0
        for key, items in values.items()
    }


def clone_state_dict(model: SoftProjectionProjector) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def save_checkpoint(
    path: Path,
    *,
    model: SoftProjectionProjector,
    variant: Variant,
    args: argparse.Namespace,
    embedding_dim: int,
    best_record: dict[str, Any],
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            'schema': 'ii42.m365.soft_projection_gate.checkpoint.v1',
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
    model = SoftProjectionProjector(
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
            encoded = model.encode(raw, mode=variant.train_mode)
            score_encoded = model.code_for_score(
                encoded,
                score_mode=variant.score_mode,
            )
            q_score = score_encoded[:queries.shape[0]]
            d_score = score_encoded[queries.shape[0]:].reshape(
                docs.shape[0],
                docs.shape[1],
                -1,
            )
            scores = score_sparse(q_score, d_score)
            recon_loss = F.mse_loss(model.reconstruct(encoded), raw)
            score_mse_loss = F.mse_loss(scores, tensors['teacher'])
            kl_loss = listwise_kl(
                scores,
                tensors['teacher'],
                student_temperature=args.student_temperature,
                teacher_temperature=args.teacher_temperature,
            )
            pair_loss = pairwise_loss(
                scores,
                tensors['labels'],
                margin=args.pairwise_margin,
            )
            gram_loss = gram_preservation_loss(raw, score_encoded)
            l1_loss = encoded.abs().mean()
            loss = (
                variant.reconstruction_weight * recon_loss
                + variant.score_mse_weight * score_mse_loss
                + variant.kl_weight * kl_loss
                + variant.pairwise_weight * pair_loss
                + variant.gram_weight * gram_loss
                + variant.l1_weight * l1_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses['loss'].append(float(loss.detach().cpu()))
            losses['reconstruction'].append(float(recon_loss.detach().cpu()))
            losses['score_mse'].append(float(score_mse_loss.detach().cpu()))
            losses['kl'].append(float(kl_loss.detach().cpu()))
            losses['pairwise'].append(float(pair_loss.detach().cpu()))
            losses['gram'].append(float(gram_loss.detach().cpu()))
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
            train_mode=variant.train_mode,
            score_mode=variant.score_mode,
        )
        candidate_metrics = candidate_eval(
            model,
            eval_rows,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            device=device,
            batch_size=args.batch_rows,
            train_mode=variant.train_mode,
            score_mode=variant.score_mode,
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
            '[m365] '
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
        '# II-42 M365 Soft Projection Gate Report',
        '',
        'M365 stays dense-only. It tests straight-through soft TopK training '
        'and a per-atom scale projection head. Evaluation remains hard TopK '
        'against exact dense ranking.',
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
        '| Variant | Train mode | Score mode | Best epoch | Exact O@10 | '
        'Exact O@20 | Exact O@100 | Candidate O@10 | NDCG tax |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for result in payload['results']:
        variant = result['variant']
        best = result['best']
        exact = best['exact_eval']
        cand = best['candidate_eval']
        lines.append(
            f"| `{variant['name']}` | `{variant['train_mode']}` | "
            f"`{variant['score_mode']}` | {best['epoch']} | "
            f"{exact['exact_top10_overlap']:.4f} | "
            f"{exact['exact_top20_overlap']:.4f} | "
            f"{exact['exact_top100_overlap']:.4f} | "
            f"{cand['candidate_top10_overlap']:.4f} | "
            f"{cand['candidate_ndcg_tax']:+.4f} |",
        )
    lines.extend([
        '',
        '## Decision Rule',
        '',
        'Promote only if this dense-only gate exceeds M364 robustly. '
        'The target remains Exact O@10 >= 0.85 and Exact O@100 >= 0.72.',
    ])
    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def load_inputs(args: argparse.Namespace) -> dict[str, Any]:
    doc_counts = count_embedding_dimensions(args.m80_dir / 'documents.jsonl')
    query_counts = count_embedding_dimensions(args.m80_dir / 'queries.jsonl')
    embedding_dim = choose_embedding_dim(
        doc_counts,
        query_counts,
        args.embedding_dim,
    )
    sample_rng = random.Random(args.seed)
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
    return {
        'doc_counts': doc_counts,
        'query_counts': query_counts,
        'embedding_dim': embedding_dim,
        'docs': docs,
        'queries': queries,
        'doc_matrix': as_matrix(docs),
        'query_matrix': as_matrix(queries),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    output_dir = args.output_dir
    ensure_dir(output_dir)
    device = choose_device(args.device)
    variants = [
        parse_variant(raw)
        for raw in (args.variant or DEFAULT_VARIANTS)
    ]
    inputs = load_inputs(args)
    docs = inputs['docs']
    queries = inputs['queries']
    doc_matrix = inputs['doc_matrix']
    query_matrix = inputs['query_matrix']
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
            embedding_dim=int(inputs['embedding_dim']),
            args=args,
            device=device,
            output_dir=output_dir,
        )
        for variant in variants
    ]
    payload = {
        'schema': 'ii42.m365.soft_projection_gate.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.time() - started_at,
        'inputs': {'m80_dir': str(args.m80_dir)},
        'arguments': serializable_args(args),
        'device': str(device),
        'docs': len(docs),
        'queries': len(queries),
        'dimension_filter': {
            'embedding_dim': int(inputs['embedding_dim']),
            'document_dimensions': stringify_counts(inputs['doc_counts']),
            'query_dimensions': stringify_counts(inputs['query_counts']),
        },
        'results': results,
    }
    json_path = output_dir / 'm365_soft_projection_gate.json'
    report_path = output_dir / 'm365_soft_projection_gate.md'
    write_json(json_path, payload)
    render_report(report_path, payload)
    print(f'[m365] wrote {json_path}', flush=True)
    print(f'[m365] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
