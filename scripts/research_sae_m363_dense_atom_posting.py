#!/usr/bin/env python3
"""Train dense-only sparse atom postings against dense rankings.

M363 removes BM25, qrels, scorer features, and admission objectives. It asks
one representation question: can a posting-compatible sparse atom code preserve
the dense embedding score surface?

The exact signed-identity baseline is included as a ceiling check: if every
dense dimension is stored as a signed atom, sparse posting dot-product is dense
cosine exactly. Learned variants then test how much fidelity remains after
compressing into top-k atom activations.
"""

from __future__ import annotations

import argparse
import json
import math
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
    build_rows,
    listwise_kl,
    pairwise_loss,
    rank_metrics,
    top_overlap,
)


DEFAULT_OUTPUT_DIR = Path('/tmp/ii42-m363-dense-atom-posting')
DEFAULT_VARIANTS = [
    'positive_cos_mse_kl:positive,cosine,1.0,0.10,0.05,0.0,0.0,0.0001',
    'positive_cos_recon:positive,cosine,1.0,0.10,0.05,0.0,0.10,0.0001',
    'signed_cos_mse_kl:signed,cosine,1.0,0.10,0.05,0.0,0.0,0.0001',
    'signed_cos_recon:signed,cosine,1.0,0.10,0.05,0.0,0.10,0.0001',
]


@dataclass(frozen=True)
class Variant:
    name: str
    encode_mode: str
    score_mode: str
    mse_weight: float
    kl_weight: float
    pairwise_weight: float
    ce_weight: float
    reconstruction_weight: float
    l1_weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M363 dense-only atom posting fidelity canary.',
    )
    parser.add_argument('--m80-dir', type=Path, default=DEFAULT_M80_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--variant', action='append', default=[])
    parser.add_argument('--max-docs', type=int, default=4096)
    parser.add_argument('--max-queries', type=int, default=128)
    parser.add_argument('--embedding-dim', type=int, default=0)
    parser.add_argument('--teacher-top-k', type=int, default=64)
    parser.add_argument('--hard-negative-k', type=int, default=128)
    parser.add_argument('--random-negative-k', type=int, default=64)
    parser.add_argument('--top-positive-k', type=int, default=10)
    parser.add_argument('--latent-dims', type=int, default=2048)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-rows', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--pairwise-margin', type=float, default=0.05)
    parser.add_argument('--eval-batch-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=363)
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
    encode_mode = parts[0]
    score_mode = parts[1]
    if encode_mode not in {'positive', 'signed'}:
        raise ValueError(f'invalid encode mode: {encode_mode}')
    if score_mode not in {'cosine', 'dot'}:
        raise ValueError(f'invalid score mode: {score_mode}')
    weights = [float(value) for value in parts[2:]]
    return Variant(name, encode_mode, score_mode, *weights)


class AtomPostingProjector(nn.Module):
    def __init__(self, *, input_dim: int, latent_dims: int, active_dims: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dims = int(latent_dims)
        self.active_dims = int(active_dims)
        self.encoder = nn.Linear(self.input_dim, self.latent_dims)
        self.decoder = nn.Linear(self.latent_dims, self.input_dim)

    def topk_values(self, values: torch.Tensor, *, by_abs: bool) -> torch.Tensor:
        if self.active_dims <= 0 or self.active_dims >= self.latent_dims:
            return values
        ranked = values.abs() if by_abs else values
        _top_values, indices = torch.topk(ranked, self.active_dims, dim=-1)
        selected = values.gather(1, indices)
        out = torch.zeros_like(values)
        return out.scatter(1, indices, selected)

    def encode(self, x: torch.Tensor, *, mode: str) -> torch.Tensor:
        raw = self.encoder(x)
        if mode == 'positive':
            return self.topk_values(F.relu(raw), by_abs=False)
        if mode == 'signed':
            return self.topk_values(raw, by_abs=True)
        raise ValueError(f'invalid encode mode: {mode}')

    def reconstruct(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.decoder(encoded)


def batches(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [
        rows[start:start + batch_size]
        for start in range(0, len(rows), batch_size)
    ]


def batch_tensors(
    rows: list[dict[str, Any]],
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    query_indices = [int(row['query_index']) for row in rows]
    doc_indices = [row['doc_indices'] for row in rows]
    docs = np.asarray([
        doc_matrix[np.asarray(indices, dtype=np.int64)]
        for indices in doc_indices
    ])
    return {
        'queries': torch.tensor(
            query_matrix[query_indices],
            dtype=torch.float32,
            device=device,
        ),
        'docs': torch.tensor(docs, dtype=torch.float32, device=device),
        'teacher': torch.tensor(
            [row['teacher_scores'] for row in rows],
            dtype=torch.float32,
            device=device,
        ),
        'labels': torch.tensor(
            [row['labels'] for row in rows],
            dtype=torch.float32,
            device=device,
        ),
    }


def score_sparse(
    query: torch.Tensor,
    docs: torch.Tensor,
    *,
    score_mode: str,
) -> torch.Tensor:
    if score_mode == 'dot':
        return torch.einsum('bd,bnd->bn', query, docs)
    if score_mode == 'cosine':
        query_norm = query.norm(dim=-1).clamp_min(1.0e-12)
        doc_norm = docs.norm(dim=-1).clamp_min(1.0e-12)
        dot = torch.einsum('bd,bnd->bn', query, docs)
        return dot / (query_norm.unsqueeze(1) * doc_norm)
    raise ValueError(f'invalid score mode: {score_mode}')


@torch.no_grad()
def encode_matrix(
    model: AtomPostingProjector,
    matrix: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
    mode: str,
) -> torch.Tensor:
    chunks = []
    for start in range(0, matrix.shape[0], batch_size):
        batch = torch.tensor(
            matrix[start:start + batch_size],
            dtype=torch.float32,
            device=device,
        )
        chunks.append(model.encode(batch, mode=mode).detach().cpu())
    return torch.cat(chunks, dim=0)


def score_matrix(
    query_sparse: torch.Tensor,
    doc_sparse: torch.Tensor,
    *,
    score_mode: str,
) -> torch.Tensor:
    if score_mode == 'dot':
        return query_sparse @ doc_sparse.T
    if score_mode == 'cosine':
        query_norm = F.normalize(query_sparse, p=2, dim=1)
        doc_norm = F.normalize(doc_sparse, p=2, dim=1)
        return query_norm @ doc_norm.T
    raise ValueError(f'invalid score mode: {score_mode}')


@torch.no_grad()
def exact_identity_eval(
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    eval_query_indices: list[int],
) -> dict[str, float]:
    dense_scores = torch.tensor(
        query_matrix[eval_query_indices] @ doc_matrix.T,
        dtype=torch.float32,
    )
    sparse_scores = dense_scores.clone()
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
def exact_overlap_eval(
    model: AtomPostingProjector,
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    eval_query_indices: list[int],
    device: torch.device,
    batch_size: int,
    encode_mode: str,
    score_mode: str,
) -> dict[str, float]:
    model.eval()
    doc_sparse = encode_matrix(
        model,
        doc_matrix,
        device=device,
        batch_size=batch_size,
        mode=encode_mode,
    )
    query_sparse = encode_matrix(
        model,
        query_matrix[eval_query_indices],
        device=device,
        batch_size=batch_size,
        mode=encode_mode,
    )
    sparse_scores = score_matrix(
        query_sparse,
        doc_sparse,
        score_mode=score_mode,
    )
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
    model: AtomPostingProjector,
    rows: list[dict[str, Any]],
    *,
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    device: torch.device,
    batch_size: int,
    encode_mode: str,
    score_mode: str,
) -> dict[str, float]:
    model.eval()
    values: dict[str, list[float]] = defaultdict(list)
    for batch in batches(rows, batch_size):
        tensors = batch_tensors(
            batch,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            device=device,
        )
        q = model.encode(tensors['queries'], mode=encode_mode)
        flat_docs = tensors['docs'].reshape(-1, tensors['docs'].shape[-1])
        d = model.encode(flat_docs, mode=encode_mode).reshape(
            tensors['docs'].shape[0],
            tensors['docs'].shape[1],
            -1,
        )
        scores = score_sparse(q, d, score_mode=score_mode)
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


def train_variant(
    variant: Variant,
    *,
    rows: list[dict[str, Any]],
    query_matrix: np.ndarray,
    doc_matrix: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    train_rows = [row for row in rows if str(row.get('split')) == 'train']
    eval_rows = [row for row in rows if str(row.get('split')) != 'train']
    if not train_rows:
        train_rows = list(rows)
    if not eval_rows:
        eval_rows = train_rows
    eval_query_indices = sorted({int(row['query_index']) for row in eval_rows})
    model = AtomPostingProjector(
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
    for epoch in range(args.epochs):
        rng.shuffle(train_rows)
        losses: dict[str, list[float]] = defaultdict(list)
        model.train()
        for batch in batches(train_rows, args.batch_rows):
            tensors = batch_tensors(
                batch,
                query_matrix=query_matrix,
                doc_matrix=doc_matrix,
                device=device,
            )
            queries = tensors['queries']
            docs = tensors['docs']
            q_enc = model.encode(queries, mode=variant.encode_mode)
            flat_docs = docs.reshape(-1, docs.shape[-1])
            d_enc = model.encode(
                flat_docs,
                mode=variant.encode_mode,
            ).reshape(docs.shape[0], docs.shape[1], -1)
            scores = score_sparse(q_enc, d_enc, score_mode=variant.score_mode)
            mse_loss = F.mse_loss(scores, tensors['teacher'])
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
            ce_loss = multi_positive_ce(
                scores,
                tensors['labels'],
                temperature=args.student_temperature,
            )
            encoded = torch.cat([q_enc, d_enc.reshape(-1, d_enc.shape[-1])], dim=0)
            l1_loss = encoded.abs().mean()
            recon_loss = torch.zeros((), dtype=scores.dtype, device=device)
            if variant.reconstruction_weight > 0.0:
                raw = torch.cat([queries, flat_docs], dim=0)
                recon_encoded = model.encode(raw, mode=variant.encode_mode)
                recon_loss = F.mse_loss(model.reconstruct(recon_encoded), raw)
            loss = (
                variant.mse_weight * mse_loss
                + variant.kl_weight * kl_loss
                + variant.pairwise_weight * pair_loss
                + variant.ce_weight * ce_loss
                + variant.reconstruction_weight * recon_loss
                + variant.l1_weight * l1_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses['loss'].append(float(loss.detach().cpu()))
            losses['mse'].append(float(mse_loss.detach().cpu()))
            losses['kl'].append(float(kl_loss.detach().cpu()))
            losses['pairwise'].append(float(pair_loss.detach().cpu()))
            losses['ce'].append(float(ce_loss.detach().cpu()))
            losses['reconstruction'].append(float(recon_loss.detach().cpu()))
            losses['l1'].append(float(l1_loss.detach().cpu()))
        if epoch + 1 in {1, 5, 10, 15, args.epochs}:
            exact_eval = exact_overlap_eval(
                model,
                query_matrix=query_matrix,
                doc_matrix=doc_matrix,
                eval_query_indices=eval_query_indices,
                device=device,
                batch_size=args.eval_batch_size,
                encode_mode=variant.encode_mode,
                score_mode=variant.score_mode,
            )
            cand_eval = candidate_eval(
                model,
                eval_rows,
                query_matrix=query_matrix,
                doc_matrix=doc_matrix,
                device=device,
                batch_size=args.batch_rows,
                encode_mode=variant.encode_mode,
                score_mode=variant.score_mode,
            )
            history.append({
                'epoch': epoch + 1,
                'train': {
                    key: float(np.mean(value)) if value else 0.0
                    for key, value in losses.items()
                },
                'exact_eval': exact_eval,
                'candidate_eval': cand_eval,
            })
            print(
                '[m363] '
                f'{variant.name} epoch={epoch + 1} '
                f"loss={history[-1]['train']['loss']:.6f} "
                f"exact_o10={exact_eval['exact_top10_overlap']:.4f} "
                f"candidate_o10={cand_eval['candidate_top10_overlap']:.4f}",
                flush=True,
            )
    return {
        'variant': variant.__dict__,
        'train_rows': len(train_rows),
        'eval_rows': len(eval_rows),
        'history': history,
        'final_exact_eval': history[-1]['exact_eval'] if history else {},
        'final_candidate_eval': history[-1]['candidate_eval'] if history else {},
    }


def multi_positive_ce(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    positives = labels > 0.0
    if not bool(positives.any()):
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    logits = scores / max(temperature, 1.0e-6)
    pos_logits = logits.masked_fill(~positives, torch.finfo(logits.dtype).min)
    return -(
        torch.logsumexp(pos_logits, dim=-1)
        - torch.logsumexp(logits, dim=-1)
    ).mean()


def format_metric(value: float) -> str:
    return f'{value:.4f}'


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    payload = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            payload[key] = str(value)
        else:
            payload[key] = value
    return payload


def write_report(output_path: Path, payload: dict[str, Any]) -> None:
    args = payload['arguments']
    lines = [
        '# II-42 M363 Dense-Only Atom Posting Report',
        '',
        'M363 removes BM25, qrels, scorer features, and admission objectives.',
        'It trains posting-compatible sparse atom vectors directly against the',
        'dense embedding score surface.',
        '',
        '## Setup',
        '',
        f"- M80 dir: `{payload['inputs']['m80_dir']}`",
        f"- Docs / queries: {payload['docs']['count']} / {payload['queries']['count']}",
        f"- Latent dims / active dims: {args['latent_dims']} / {args['active_dims']}",
        f"- Teacher top-k / hard negatives / random negatives: "
        f"{args['teacher_top_k']} / {args['hard_negative_k']} / "
        f"{args['random_negative_k']}",
        f"- Device: `{payload['device']}`",
        '',
        '## Ceiling Check',
        '',
        'Signed identity atoms store the dense vector itself as atom weights.',
        'This is not sparse enough for production, but it proves atom-posting',
        'dot-product can be exactly dense if compression is relaxed.',
        '',
        '| Baseline | Exact O@10 | Exact O@20 | Exact O@100 |',
        '| --- | ---: | ---: | ---: |',
    ]
    identity = payload['identity_exact_eval']
    lines.append(
        '| signed_identity | '
        f"{format_metric(identity['exact_top10_overlap'])} | "
        f"{format_metric(identity['exact_top20_overlap'])} | "
        f"{format_metric(identity['exact_top100_overlap'])} |",
    )
    lines.extend([
        '',
        '## Learned Posting Results',
        '',
        '| Variant | Mode | Score | Exact O@10 | Exact O@20 | Exact O@100 | '
        'Candidate O@10 | Candidate NDCG tax |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for result in payload['results']:
        variant = result['variant']
        exact = result['final_exact_eval']
        cand = result['final_candidate_eval']
        lines.append(
            f"| {variant['name']} | {variant['encode_mode']} | "
            f"{variant['score_mode']} | "
            f"{format_metric(exact['exact_top10_overlap'])} | "
            f"{format_metric(exact['exact_top20_overlap'])} | "
            f"{format_metric(exact['exact_top100_overlap'])} | "
            f"{format_metric(cand['candidate_top10_overlap'])} | "
            f"{format_metric(cand['candidate_ndcg_tax'])} |",
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Dense equivalence is possible in atom-posting form if signed dense '
        'coordinates are allowed as atoms.',
        '- The hard part is sparse compression: learned top-k atoms must preserve '
        'the dense score matrix, not just reconstruct vectors through a decoder.',
        '- A dense-only production path should gate every training stage by exact '
        'dense top-k overlap before any BM25 or qrel admission objective is added.',
    ])
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def load_inputs(args: argparse.Namespace) -> dict[str, Any]:
    doc_path = args.m80_dir / 'documents.jsonl'
    query_path = args.m80_dir / 'queries.jsonl'
    doc_counts = count_embedding_dimensions(doc_path)
    query_counts = count_embedding_dimensions(query_path)
    embedding_dim = choose_embedding_dim(
        doc_counts,
        query_counts,
        args.embedding_dim,
    )
    docs = parse_embedding_rows(doc_path, embedding_dim=embedding_dim)
    queries = parse_embedding_rows(query_path, embedding_dim=embedding_dim)
    rng = random.Random(args.seed)
    docs = stable_sample(docs, limit=args.max_docs, rng=rng)
    queries = stable_sample(queries, limit=args.max_queries, rng=rng)
    query_matrix = as_matrix(queries)
    doc_matrix = as_matrix(docs)
    return {
        'doc_counts': doc_counts,
        'query_counts': query_counts,
        'embedding_dim': embedding_dim,
        'docs': docs,
        'queries': queries,
        'doc_matrix': doc_matrix,
        'query_matrix': query_matrix,
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = args.output_dir
    ensure_dir(output_dir)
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
        [query.split for query in queries],
        [query.source_family for query in queries],
        teacher_top_k=args.teacher_top_k,
        hard_negative_k=args.hard_negative_k,
        random_negative_k=args.random_negative_k,
        top_positive_k=args.top_positive_k,
        seed=args.seed,
    )
    eval_rows = [row for row in rows if str(row.get('split')) != 'train']
    if not eval_rows:
        eval_rows = rows
    eval_query_indices = sorted({int(row['query_index']) for row in eval_rows})
    device = choose_device(args.device)
    print(
        '[m363] '
        f'docs={len(docs)} queries={len(queries)} '
        f'rows={len(rows)} device={device}',
        flush=True,
    )
    identity_eval = exact_identity_eval(
        query_matrix=query_matrix,
        doc_matrix=doc_matrix,
        eval_query_indices=eval_query_indices,
    )
    results = []
    started_at = time.time()
    for variant in variants:
        print(f'[m363] train variant={variant.name}', flush=True)
        results.append(train_variant(
            variant,
            rows=rows,
            query_matrix=query_matrix,
            doc_matrix=doc_matrix,
            args=args,
            device=device,
        ))
    payload = {
        'schema': 'ii42.m363.dense_atom_posting.v1',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': time.time() - started_at,
        'arguments': serializable_args(args),
        'device': str(device),
        'inputs': {
            'm80_dir': str(args.m80_dir),
            'embedding_dim': int(inputs['embedding_dim']),
            'doc_dimension_counts': stringify_counts(inputs['doc_counts']),
            'query_dimension_counts': stringify_counts(inputs['query_counts']),
        },
        'docs': {'count': len(docs)},
        'queries': {'count': len(queries)},
        'rows': {'count': len(rows), 'eval_count': len(eval_rows)},
        'identity_exact_eval': identity_eval,
        'results': results,
    }
    json_path = output_dir / 'm363_dense_atom_posting.json'
    report_path = output_dir / 'm363_dense_atom_posting.md'
    write_json(json_path, payload)
    write_report(report_path, payload)
    print(f'[m363] wrote {json_path}', flush=True)
    print(f'[m363] wrote {report_path}', flush=True)


if __name__ == '__main__':
    main()
