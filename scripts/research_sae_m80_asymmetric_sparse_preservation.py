#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from research_sae_common import TopKSAE, ensure_dir, write_json
from research_sae_m80_sparse_preservation import (
    DEFAULT_CORPUS_DIR,
    build_candidate_tensors,
    cap_sequence,
    dense_scores,
    encode_rows,
    load_dense_student,
    masked_kl,
    required_document_ids,
    required_query_ids,
    subset_text_rows,
)
from research_sae_m80_trainable_dense_student import (
    CandidateExample,
    batches,
    choose_device,
    load_candidate_rows,
    load_text_rows,
    ranking_metrics,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m80/asymmetric-sparse-preservation'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M80-A2 asymmetric query/document sparse preservation.',
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--dense-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-query-dims', type=int, default=128)
    parser.add_argument('--active-doc-dims', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--candidate-batch-rows', type=int, default=8)
    parser.add_argument('--max-text-records', type=int, default=4096)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--candidate-kl-weight', type=float, default=1.0)
    parser.add_argument('--reconstruction-weight', type=float, default=1.0)
    parser.add_argument('--activation-l1-weight', type=float, default=1.0e-4)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--score-normalize-sparse', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--seed', type=int, default=80)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--save-checkpoint', action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def make_loader(vectors: Sequence[torch.Tensor], *, batch_size: int) -> DataLoader:
    matrix = torch.stack(list(vectors)).float()
    return DataLoader(TensorDataset(matrix), batch_size=batch_size, shuffle=True)


def sparse_scores(
    *,
    query_model: TopKSAE,
    doc_model: TopKSAE,
    queries: torch.Tensor,
    docs: torch.Tensor,
    normalize: bool,
) -> torch.Tensor:
    query_sparse = query_model.encode_topk(queries)
    flat_docs = docs.reshape(-1, docs.shape[-1])
    doc_sparse = doc_model.encode_topk(flat_docs).reshape(
        docs.shape[0],
        docs.shape[1],
        -1,
    )
    if normalize:
        query_sparse = F.normalize(query_sparse, dim=-1)
        doc_sparse = F.normalize(doc_sparse, dim=-1)
    return torch.einsum('bd,bnd->bn', query_sparse, doc_sparse)


def reconstruction_step(
    model: TopKSAE,
    loader_iter: Any,
    loader: DataLoader,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    try:
        (batch,) = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)
        (batch,) = next(loader_iter)
    batch = batch.to(device)
    reconstruction, sparse = model(batch)
    recon = torch.mean((reconstruction - batch) ** 2)
    l1 = torch.mean(torch.abs(sparse))
    return recon, l1, loader_iter


def train_epoch(
    *,
    query_model: TopKSAE,
    doc_model: TopKSAE,
    query_loader: DataLoader,
    doc_loader: DataLoader,
    candidate_rows: Sequence[CandidateExample],
    doc_vectors: dict[str, torch.Tensor],
    query_vectors: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    query_model.train()
    doc_model.train()
    query_iter = iter(query_loader)
    doc_iter = iter(doc_loader)
    candidate_batches = batches(
        candidate_rows,
        batch_size=args.candidate_batch_rows,
    )
    losses: dict[str, list[float]] = defaultdict(list)
    steps = max(len(query_loader), len(doc_loader), len(candidate_batches), 1)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        q_recon, q_l1, query_iter = reconstruction_step(
            query_model,
            query_iter,
            query_loader,
            device=device,
        )
        d_recon, d_l1, doc_iter = reconstruction_step(
            doc_model,
            doc_iter,
            doc_loader,
            device=device,
        )
        recon = 0.5 * (q_recon + d_recon)
        l1 = 0.5 * (q_l1 + d_l1)
        loss = args.reconstruction_weight * recon + args.activation_l1_weight * l1
        kl = torch.zeros((), dtype=torch.float32, device=device)
        if candidate_batches:
            rows = candidate_batches[step % len(candidate_batches)]
            tensors = build_candidate_tensors(
                rows,
                doc_vectors=doc_vectors,
                query_vectors=query_vectors,
                device=device,
            )
            teacher = dense_scores(tensors['queries'], tensors['docs'])
            student = sparse_scores(
                query_model=query_model,
                doc_model=doc_model,
                queries=tensors['queries'],
                docs=tensors['docs'],
                normalize=args.score_normalize_sparse,
            )
            kl = masked_kl(
                student,
                teacher,
                tensors['mask'],
                student_temperature=args.student_temperature,
                teacher_temperature=args.teacher_temperature,
            )
            loss = loss + args.candidate_kl_weight * kl
        loss.backward()
        optimizer.step()
        losses['loss'].append(float(loss.detach().cpu()))
        losses['reconstruction'].append(float(recon.detach().cpu()))
        losses['activation_l1'].append(float(l1.detach().cpu()))
        losses['candidate_kl'].append(float(kl.detach().cpu()))
    return {
        key: sum(values) / max(1, len(values))
        for key, values in losses.items()
    }


@torch.no_grad()
def evaluate(
    *,
    query_model: TopKSAE,
    doc_model: TopKSAE,
    rows: Sequence[CandidateExample],
    doc_vectors: dict[str, torch.Tensor],
    query_vectors: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    query_model.eval()
    doc_model.eval()
    accum: dict[str, dict[str, list[float]]] = {
        'dense': defaultdict(list),
        'sparse': defaultdict(list),
    }
    by_family: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: {'dense': defaultdict(list), 'sparse': defaultdict(list)},
    )
    for batch_rows in batches(rows, batch_size=args.candidate_batch_rows):
        tensors = build_candidate_tensors(
            batch_rows,
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
            device=device,
        )
        dense = dense_scores(tensors['queries'], tensors['docs'])
        sparse = sparse_scores(
            query_model=query_model,
            doc_model=doc_model,
            queries=tensors['queries'],
            docs=tensors['docs'],
            normalize=args.score_normalize_sparse,
        )
        dense = dense.masked_fill(~tensors['mask'], -1.0e9)
        sparse = sparse.masked_fill(~tensors['mask'], -1.0e9)
        for index, row in enumerate(batch_rows):
            for label, scores in [('dense', dense), ('sparse', sparse)]:
                metrics = ranking_metrics(scores[index], tensors['labels'][index])
                for key, value in metrics.items():
                    accum[label][key].append(value)
                    by_family[row.source_family][label][key].append(value)
    out = {
        label: {
            key: float(sum(values) / max(1, len(values)))
            for key, values in metrics.items()
        }
        for label, metrics in accum.items()
    }
    out['sparse_tax'] = {
        key: out['sparse'].get(key, 0.0) - out['dense'].get(key, 0.0)
        for key in sorted(set(out['dense']) | set(out['sparse']))
    }
    out['rows'] = len(rows)
    out['by_family'] = {
        family: {
            label: {
                key: float(sum(values) / max(1, len(values)))
                for key, values in metrics.items()
            }
            for label, metrics in labels.items()
        }
        for family, labels in by_family.items()
    }
    return out


def render_report(path: Path, payload: dict[str, Any]) -> None:
    metrics = payload['eval_metrics']
    lines = [
        '# M80-A2 Asymmetric Sparse Preservation Report',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `latent_dims`: `{payload['arguments']['latent_dims']}`",
        f"- `active_query_dims`: `{payload['arguments']['active_query_dims']}`",
        f"- `active_doc_dims`: `{payload['arguments']['active_doc_dims']}`",
        '',
        '## Dense vs Sparse Candidate Metrics',
        '',
        '| Source | Recall@10 | MRR | NDCG@10 |',
        '| --- | ---: | ---: | ---: |',
    ]
    for source in ['dense', 'sparse']:
        row = metrics[source]
        lines.append(
            f"| `{source}` | {row.get('recall_at_10', 0.0):.4f} | "
            f"{row.get('mrr', 0.0):.4f} | "
            f"{row.get('ndcg_at_10', 0.0):.4f} |"
        )
    tax = metrics['sparse_tax']
    lines.extend(
        [
            '',
            '## Sparse Tax',
            '',
            '| Metric | Sparse - dense |',
            '| --- | ---: |',
            f"| `recall_at_10` | {tax.get('recall_at_10', 0.0):+.4f} |",
            f"| `mrr` | {tax.get('mrr', 0.0):+.4f} |",
            f"| `ndcg_at_10` | {tax.get('ndcg_at_10', 0.0):+.4f} |",
            '',
            '## Source-Family Breakdown',
            '',
            '| Family | Source | Recall@10 | MRR | NDCG@10 |',
            '| --- | --- | ---: | ---: | ---: |',
        ]
    )
    for family, family_metrics in sorted(metrics['by_family'].items()):
        for source in ['dense', 'sparse']:
            row = family_metrics[source]
            lines.append(
                f"| `{family}` | `{source}` | "
                f"{row.get('recall_at_10', 0.0):.4f} | "
                f"{row.get('mrr', 0.0):.4f} | "
                f"{row.get('ndcg_at_10', 0.0):.4f} |"
            )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    ensure_dir(args.output_dir)
    device = choose_device(args.device)
    documents = load_text_rows(args.corpus_dir / 'documents.jsonl')
    queries = load_text_rows(args.corpus_dir / 'queries.jsonl')
    examples = load_candidate_rows(args.corpus_dir / 'candidate_rows.jsonl')
    train_rows = [row for row in examples if row.split == 'train']
    eval_rows = [row for row in examples if row.split != 'train'] or train_rows
    train_rows = cap_sequence(train_rows, limit=args.max_train_rows)
    eval_rows = cap_sequence(eval_rows, limit=args.max_eval_rows)
    candidate_rows = [*train_rows, *eval_rows]
    documents_to_encode = subset_text_rows(
        documents,
        required_ids=required_document_ids(candidate_rows),
        fill_limit=args.max_text_records,
    )
    queries_to_encode = subset_text_rows(
        queries,
        required_ids=required_query_ids(candidate_rows),
        fill_limit=args.max_text_records,
    )

    dense_model, dense_args = load_dense_student(args.dense_checkpoint, device=device)
    doc_vectors = encode_rows(
        dense_model,
        documents_to_encode,
        prefix=str(dense_args.document_prefix),
        batch_size=int(dense_args.encode_batch_size),
    )
    query_vectors = encode_rows(
        dense_model,
        queries_to_encode,
        prefix=str(dense_args.query_prefix),
        batch_size=int(dense_args.encode_batch_size),
    )
    doc_loader = make_loader(doc_vectors.values(), batch_size=args.batch_size)
    query_loader = make_loader(query_vectors.values(), batch_size=args.batch_size)
    input_dim = next(iter(doc_vectors.values())).shape[-1]
    query_model = TopKSAE(
        input_dim=input_dim,
        latent_dims=args.latent_dims,
        active_dims=args.active_query_dims,
    ).to(device)
    doc_model = TopKSAE(
        input_dim=input_dim,
        latent_dims=args.latent_dims,
        active_dims=args.active_doc_dims,
    ).to(device)
    optimizer = torch.optim.AdamW(
        [*query_model.parameters(), *doc_model.parameters()],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    history = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        metrics = train_epoch(
            query_model=query_model,
            doc_model=doc_model,
            query_loader=query_loader,
            doc_loader=doc_loader,
            candidate_rows=train_rows,
            doc_vectors=doc_vectors,
            query_vectors=query_vectors,
            optimizer=optimizer,
            args=args,
            device=device,
        )
        metrics['epoch'] = epoch + 1
        history.append(metrics)
        print(json.dumps(metrics, sort_keys=True), flush=True)

    eval_metrics = evaluate(
        query_model=query_model,
        doc_model=doc_model,
        rows=eval_rows,
        doc_vectors=doc_vectors,
        query_vectors=query_vectors,
        args=args,
        device=device,
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'dense_checkpoint': str(args.dense_checkpoint),
        'corpus_dir': str(args.corpus_dir),
        'output_dir': str(args.output_dir),
        'train_rows': len(train_rows),
        'eval_rows': len(eval_rows),
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'train_history': history,
        'eval_metrics': eval_metrics,
    }
    write_json(args.output_dir / 'metrics.json', payload)
    if args.save_checkpoint:
        torch.save(
            {
                'query_state_dict': query_model.state_dict(),
                'doc_state_dict': doc_model.state_dict(),
                'arguments': payload['arguments'],
                'input_dim': int(input_dim),
            },
            args.output_dir / 'm80_asymmetric_sparse_sae.pt',
        )
    render_report(args.output_dir / 'summary.md', payload)
    print(f'wrote M80-A2 asymmetric sparse preservation -> {args.output_dir}')
    print(json.dumps(eval_metrics, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
