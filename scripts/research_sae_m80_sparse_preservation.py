#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from research_sae_common import TopKSAE, ensure_dir, write_json
from research_sae_m80_trainable_dense_student import (
    CandidateExample,
    SentenceTransformerDenseStudent,
    TextRow,
    batches,
    choose_device,
    load_candidate_rows,
    load_text_rows,
    ranking_metrics,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m80'
    / 'neutral-stage-a-v0'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m80/sparse-preservation'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train and evaluate M80-A2 dense-to-sparse SAE preservation.',
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--dense-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--latent-dims', type=int, default=2048)
    parser.add_argument('--active-dims', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--candidate-batch-rows', type=int, default=8)
    parser.add_argument('--max-text-records', type=int, default=0)
    parser.add_argument('--max-train-rows', type=int, default=0)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--candidate-kl-weight', type=float, default=0.20)
    parser.add_argument('--reconstruction-weight', type=float, default=1.0)
    parser.add_argument('--activation-l1-weight', type=float, default=1.0e-4)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--score-normalize-sparse', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--seed', type=int, default=80)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--save-checkpoint', action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def namespace_from_checkpoint(payload: dict[str, Any]) -> argparse.Namespace:
    values = dict(payload['args'])
    path_keys = {'corpus_dir', 'output_dir'}
    for key in path_keys:
        if key in values:
            values[key] = Path(values[key])
    return argparse.Namespace(**values)


def load_dense_student(
    checkpoint: Path,
    *,
    device: torch.device,
) -> tuple[SentenceTransformerDenseStudent, argparse.Namespace]:
    payload = torch.load(
        checkpoint,
        map_location=torch.device(device),
        weights_only=False,
    )
    dense_args = namespace_from_checkpoint(payload)
    model = SentenceTransformerDenseStudent(
        model_id=dense_args.model_id,
        output_dim=int(dense_args.output_dim),
        projection_mode=dense_args.projection_mode,
        projection_hidden_dim=int(dense_args.projection_hidden_dim),
        device=device,
        trust_remote_code=bool(dense_args.trust_remote_code),
        train_mode=dense_args.encoder_train_mode,
        train_last_n_layers=int(dense_args.train_last_n_layers),
        gradient_checkpointing=bool(dense_args.gradient_checkpointing),
        max_seq_length=int(dense_args.max_seq_length),
        attn_implementation=dense_args.attn_implementation,
        disable_memory_efficient_attention=bool(
            dense_args.disable_memory_efficient_attention,
        ),
        disable_unpad_inputs=bool(dense_args.disable_unpad_inputs),
        encode_batch_size=int(dense_args.encode_batch_size),
    ).to(device)
    model.load_state_dict(payload['model_state_dict'])
    model.eval()
    return model, dense_args


@torch.no_grad()
def encode_rows(
    model: SentenceTransformerDenseStudent,
    rows: dict[str, TextRow],
    *,
    prefix: str,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    ids = list(rows)
    out: dict[str, torch.Tensor] = {}
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start:start + batch_size]
        texts = [prefix + rows[row_id].text for row_id in batch_ids]
        vectors = model(texts).detach().cpu()
        for row_id, vector in zip(batch_ids, vectors):
            out[row_id] = vector.float()
    return out


def cap_sequence[T](rows: Sequence[T], *, limit: int) -> list[T]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    return list(rows[:limit])


def required_document_ids(rows: Sequence[CandidateExample]) -> set[str]:
    return {doc_id for row in rows for doc_id in row.doc_ids}


def required_query_ids(rows: Sequence[CandidateExample]) -> set[str]:
    return {row.query_id for row in rows}


def subset_text_rows(
    rows: dict[str, TextRow],
    *,
    required_ids: set[str],
    fill_limit: int,
) -> dict[str, TextRow]:
    if fill_limit <= 0:
        return dict(rows)
    selected: dict[str, TextRow] = {
        row_id: rows[row_id]
        for row_id in sorted(required_ids)
        if row_id in rows
    }
    for row_id, row in rows.items():
        if len(selected) >= fill_limit:
            break
        selected.setdefault(row_id, row)
    return selected


def build_candidate_tensors(
    rows: Sequence[CandidateExample],
    *,
    doc_vectors: dict[str, torch.Tensor],
    query_vectors: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    max_docs = max(len(row.doc_ids) for row in rows)
    dim = next(iter(doc_vectors.values())).shape[-1]
    queries = torch.zeros((len(rows), dim), dtype=torch.float32, device=device)
    docs = torch.zeros((len(rows), max_docs, dim), dtype=torch.float32, device=device)
    labels = torch.zeros((len(rows), max_docs), dtype=torch.float32, device=device)
    mask = torch.zeros((len(rows), max_docs), dtype=torch.bool, device=device)
    for row_index, row in enumerate(rows):
        queries[row_index] = query_vectors[row.query_id].to(device)
        for doc_index, doc_id in enumerate(row.doc_ids):
            docs[row_index, doc_index] = doc_vectors[doc_id].to(device)
            labels[row_index, doc_index] = row.labels[doc_index]
            mask[row_index, doc_index] = True
    return {
        'queries': queries,
        'docs': docs,
        'labels': labels,
        'mask': mask,
    }


def masked_kl(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    mask: torch.Tensor,
    *,
    student_temperature: float,
    teacher_temperature: float,
) -> torch.Tensor:
    logits = scores / student_temperature
    teacher_logits = teacher_scores / teacher_temperature
    logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    teacher_logits = teacher_logits.masked_fill(
        ~mask,
        torch.finfo(teacher_logits.dtype).min,
    )
    teacher = F.softmax(teacher_logits, dim=-1).masked_fill(~mask, 0.0)
    return F.kl_div(F.log_softmax(logits, dim=-1), teacher, reduction='batchmean')


def sparse_scores(
    model: TopKSAE,
    queries: torch.Tensor,
    docs: torch.Tensor,
    *,
    normalize: bool,
) -> torch.Tensor:
    query_sparse = model.encode_topk(queries)
    flat_docs = docs.reshape(-1, docs.shape[-1])
    doc_sparse = model.encode_topk(flat_docs).reshape(
        docs.shape[0],
        docs.shape[1],
        -1,
    )
    if normalize:
        query_sparse = F.normalize(query_sparse, dim=-1)
        doc_sparse = F.normalize(doc_sparse, dim=-1)
    return torch.einsum('bd,bnd->bn', query_sparse, doc_sparse)


def dense_scores(queries: torch.Tensor, docs: torch.Tensor) -> torch.Tensor:
    return torch.einsum(
        'bd,bnd->bn',
        F.normalize(queries, dim=-1),
        F.normalize(docs, dim=-1),
    )


def train_epoch(
    model: TopKSAE,
    *,
    text_loader: DataLoader,
    candidate_rows: Sequence[CandidateExample],
    doc_vectors: dict[str, torch.Tensor],
    query_vectors: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    text_iter = iter(text_loader)
    candidate_batches = batches(
        candidate_rows,
        batch_size=args.candidate_batch_rows,
    )
    if not candidate_batches:
        candidate_batches = []
    losses: dict[str, list[float]] = defaultdict(list)
    steps = max(len(text_loader), len(candidate_batches), 1)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        try:
            (text_batch,) = next(text_iter)
        except StopIteration:
            text_iter = iter(text_loader)
            (text_batch,) = next(text_iter)
        text_batch = text_batch.to(device)
        reconstruction, sparse = model(text_batch)
        recon = torch.mean((reconstruction - text_batch) ** 2)
        l1 = torch.mean(torch.abs(sparse))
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
                model,
                tensors['queries'],
                tensors['docs'],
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
    model: TopKSAE,
    rows: Sequence[CandidateExample],
    *,
    doc_vectors: dict[str, torch.Tensor],
    query_vectors: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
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
            model,
            tensors['queries'],
            tensors['docs'],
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
        '# M80-A2 Sparse Preservation Report',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `dense_checkpoint`: `{payload['dense_checkpoint']}`",
        f"- `latent_dims`: `{payload['arguments']['latent_dims']}`",
        f"- `active_dims`: `{payload['arguments']['active_dims']}`",
        f"- `train_rows`: `{payload['train_rows']}`",
        f"- `eval_rows`: `{payload['eval_rows']}`",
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
    text_vectors = list(doc_vectors.values()) + list(query_vectors.values())
    text_vectors = cap_sequence(text_vectors, limit=args.max_text_records)
    matrix = torch.stack(text_vectors).float()
    dataset = TensorDataset(matrix)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    sae = TopKSAE(
        input_dim=matrix.shape[-1],
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
    ).to(device)
    optimizer = torch.optim.AdamW(
        sae.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    history = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        metrics = train_epoch(
            sae,
            text_loader=loader,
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
        sae,
        eval_rows,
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
        'text_records': len(text_vectors),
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
                'state_dict': sae.state_dict(),
                'arguments': payload['arguments'],
                'input_dim': int(matrix.shape[-1]),
            },
            args.output_dir / 'm80_sparse_sae.pt',
        )
    render_report(args.output_dir / 'summary.md', payload)
    print(f'wrote M80-A2 sparse preservation -> {args.output_dir}')
    print(json.dumps(eval_metrics, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
