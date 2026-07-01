#!/usr/bin/env python3
"""M412 trainable student dense distillation.

M412 fine-tunes a compact text encoder toward the materialized dense teacher.
The loss is dense imitation only; qrels remain evaluation-only.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    l2_normalize,
    summarize,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    parse_csv,
    split_queries,
)
from research_sae_m401_structural_dense_tail_distillation import (
    build_targets,
    evaluate_routes,
    make_route,
)
from research_sae_m404_multitask_dense_preservation import resolve_task_roots
from research_sae_m408_staged_text_to_posting import (
    PostingTensors,
    active_jaccard,
    mse,
    row_cosine,
    sample_indices,
)
from research_sae_m410_encoder_parity_posting import postprocess_encoded
from research_sae_m411_frozen_student_dense_head import DenseHead, parse_int_csv


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m412-trainable-student-dense-distill')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_STUDENT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


@dataclass(frozen=True)
class TextDenseRow:
    text: str
    target: np.ndarray
    query: bool


class TextDenseDataset(Dataset[TextDenseRow]):
    def __init__(self, rows: Sequence[TextDenseRow]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> TextDenseRow:
        return self.rows[index]


class TrainableDenseStudent(nn.Module):
    def __init__(
        self,
        *,
        base_model: Any,
        dropout: float,
        head_hidden_dims: Sequence[int],
        output_dims: int,
    ):
        super().__init__()
        self.base_model = base_model
        hidden_size = int(base_model.config.hidden_size)
        self.head = DenseHead(
            hidden_dims=head_hidden_dims,
            input_dims=hidden_size,
            output_dims=output_dims,
            dropout=dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = mean_pool(outputs.last_hidden_state, attention_mask)
        hidden = F.normalize(hidden, p=2.0, dim=1, eps=1.0e-12)
        projected = self.head(hidden)
        return F.normalize(projected, p=2.0, dim=1, eps=1.0e-12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M412 trainable dense student canary.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--student-model', default=DEFAULT_STUDENT_MODEL)
    parser.add_argument('--student-query-prefix', default='')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-batch-size', type=int, default=64)
    parser.add_argument('--project-batch-size', type=int, default=256)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--max-train-rows', type=int, default=16384)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--checkpoint-every-epochs', type=int, default=0)
    parser.add_argument('--head-hidden-dims', default='1024')
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--head-learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--train-last-layers', type=int, default=2)
    parser.add_argument('--cosine-weight', type=float, default=1.0)
    parser.add_argument('--mse-weight', type=float, default=1.0)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--eval-rows', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=412)
    parser.add_argument('--report-name', default='m412_trainable_student.md')
    parser.add_argument('--json-name', default='m412_trainable_student.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m412] {message}', flush=True)


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'load {task}')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    eval_qrels = {
        queries.ids[int(index)]: qrels[queries.ids[int(index)]]
        for index in eval_queries.tolist()
        if queries.ids[int(index)] in qrels
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_queries={len(train_queries)} eval_queries={len(eval_queries)}',
    )
    log(f'{task}: build deterministic posting teacher')
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    log(f'{task}: train student')
    model, tokenizer, training = train_student(
        doc_texts=documents.texts,
        query_texts=queries.texts,
        doc_targets=documents.matrix,
        query_targets=queries.matrix,
        args=args,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    log(f'{task}: project documents')
    student_doc_dense = project_texts(
        model=model,
        tokenizer=tokenizer,
        texts=documents.texts,
        query=False,
        args=args,
    )
    log(f'{task}: project queries')
    student_query_dense = project_texts(
        model=model,
        tokenizer=tokenizer,
        texts=queries.texts,
        query=True,
        args=args,
    )
    tensors = postprocess_encoded(
        doc_matrix=student_doc_dense,
        query_matrix=student_query_dense,
        targets=targets,
        args=args,
    )
    diagnostics = {
        'trainable_student_dense': {
            'representation': representation_metrics(
                tensors=tensors,
                student_doc_dense=student_doc_dense,
                student_query_dense=student_query_dense,
                teacher_doc_dense=documents.matrix,
                teacher_query_dense=queries.matrix,
                targets=targets,
                args=args,
                seed=args.seed + len(task),
            ),
            'training': training,
        },
    }
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    routes = [
        make_route(
            name='m412_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
        make_route(
            name='m412_student_structural_tail',
            doc_rot=tensors.doc_coord,
            query_rot=tensors.query_coord,
            doc_sketch=tensors.doc_sketch,
            query_sketch=tensors.query_sketch,
            args=args,
        ),
    ]
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
        'exact_dense_student': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=student_doc_dense,
            query_matrix=student_query_dense,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    log(f'{task}: evaluate routes')
    sources.update(
        evaluate_routes(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            routes=routes,
            bm25=bm25,
            args=args,
        ),
    )
    return {
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
    }


def train_student(
    *,
    doc_texts: Sequence[str],
    query_texts: Sequence[str],
    doc_targets: np.ndarray,
    query_targets: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> tuple[TrainableDenseStudent, Any, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = resolve_torch_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model)
    base_model = AutoModel.from_pretrained(args.student_model)
    configure_trainable_layers(base_model, args.train_last_layers)
    model = TrainableDenseStudent(
        base_model=base_model,
        dropout=args.dropout,
        head_hidden_dims=parse_int_csv(args.head_hidden_dims),
        output_dims=doc_targets.shape[1],
    ).to(device)
    rows = build_training_rows(
        doc_texts=doc_texts,
        query_texts=query_texts,
        doc_targets=doc_targets,
        query_targets=query_targets,
        max_rows=args.max_train_rows,
        rng=rng,
    )
    loader = DataLoader(
        TextDenseDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_rows(batch, tokenizer=tokenizer, args=args),
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        build_optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )
    traces: dict[str, list[float]] = {'cosine': [], 'loss': [], 'mse': []}
    model.train()
    for epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for batch in loader:
            input_ids, attention_mask, targets = move_batch(batch, device)
            predicted = model(input_ids=input_ids, attention_mask=attention_mask)
            cosine_loss = 1.0 - torch.sum(predicted * targets, dim=1).mean()
            mse_loss = F.mse_loss(predicted, targets)
            loss = args.cosine_weight * cosine_loss + args.mse_weight * mse_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_values['cosine'].append(float(cosine_loss.detach().cpu()))
            epoch_values['loss'].append(float(loss.detach().cpu()))
            epoch_values['mse'].append(float(mse_loss.detach().cpu()))
        for key, values_for_key in epoch_values.items():
            traces[key].append(round(float(np.mean(values_for_key)), 8))
        log(
            'epoch '
            f'{epoch + 1}/{args.epochs}: '
            f"loss={traces['loss'][-1]:.6f} "
            f"cosine={traces['cosine'][-1]:.6f} "
            f"mse={traces['mse'][-1]:.8f}",
        )
        if (
            args.checkpoint_every_epochs > 0
            and (epoch + 1) % args.checkpoint_every_epochs == 0
        ):
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                args=args,
            )
    model.cpu()
    model.eval()
    return model, tokenizer, {
        'checkpoint_every_epochs': args.checkpoint_every_epochs,
        'device': str(device),
        'epochs': args.epochs,
        'head_hidden_dims': parse_int_csv(args.head_hidden_dims),
        'max_train_rows': args.max_train_rows,
        'rows': len(rows),
        'train_last_layers': args.train_last_layers,
        'trainable_parameters': count_trainable_parameters(model),
        'variant': 'trainable_student_dense',
        **{f'{key}_trace': values for key, values in traces.items()},
    }


def build_training_rows(
    *,
    doc_texts: Sequence[str],
    query_texts: Sequence[str],
    doc_targets: np.ndarray,
    query_targets: np.ndarray,
    max_rows: int,
    rng: np.random.Generator,
) -> list[TextDenseRow]:
    if max_rows <= 0:
        doc_indices = np.arange(len(doc_texts), dtype=np.int64)
        query_indices = np.arange(len(query_texts), dtype=np.int64)
    else:
        query_count = min(len(query_texts), max_rows)
        doc_count = min(len(doc_texts), max_rows - query_count)
        query_indices = rng.choice(len(query_texts), size=query_count, replace=False)
        doc_indices = rng.choice(len(doc_texts), size=doc_count, replace=False)
    rows = [
        TextDenseRow(doc_texts[int(index)], doc_targets[int(index)], False)
        for index in doc_indices.tolist()
    ]
    rows.extend(
        TextDenseRow(query_texts[int(index)], query_targets[int(index)], True)
        for index in query_indices.tolist()
    )
    return rows


def save_checkpoint(
    *,
    model: TrainableDenseStudent,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    args: argparse.Namespace,
) -> None:
    checkpoint_dir = args.output_root / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f'epoch_{epoch:04d}.pt'
    torch.save(
        {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'student_model': args.student_model,
            'student_query_prefix': args.student_query_prefix,
            'train_last_layers': args.train_last_layers,
        },
        path,
    )
    log(f'wrote checkpoint: {path}')


def configure_trainable_layers(base_model: Any, train_last_layers: int) -> None:
    if train_last_layers < 0:
        for parameter in base_model.parameters():
            parameter.requires_grad = True
        return
    for parameter in base_model.parameters():
        parameter.requires_grad = False
    layers = getattr(getattr(base_model, 'encoder', None), 'layer', None)
    if layers is None:
        return
    for layer in list(layers)[-train_last_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True


def build_optimizer_groups(
    model: TrainableDenseStudent,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    base_params = [
        parameter
        for parameter in model.base_model.parameters()
        if parameter.requires_grad
    ]
    groups = [{'params': model.head.parameters(), 'lr': args.head_learning_rate}]
    if base_params:
        groups.append({'params': base_params, 'lr': args.learning_rate})
    return groups


def collate_rows(
    rows: Sequence[TextDenseRow],
    *,
    tokenizer: Any,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    texts = [row.text[:args.max_chars] for row in rows]
    values = [
        f'{args.student_query_prefix}{text}'
        if row.query and args.student_query_prefix
        else text
        for row, text in zip(rows, texts, strict=True)
    ]
    encoded = tokenizer(
        values,
        max_length=args.max_seq_length,
        padding=True,
        truncation=True,
        return_tensors='pt',
    )
    targets = torch.tensor(
        l2_normalize(np.asarray([row.target for row in rows], dtype=np.float32)),
        dtype=torch.float32,
    )
    return encoded['input_ids'], encoded['attention_mask'], targets


def move_batch(
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return tuple(value.to(device) for value in batch)  # type: ignore[return-value]


def mean_pool(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
    summed = torch.sum(token_embeddings * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1.0e-12)
    return summed / counts


def resolve_torch_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def project_texts(
    *,
    model: TrainableDenseStudent,
    tokenizer: Any,
    texts: Sequence[str],
    query: bool,
    args: argparse.Namespace,
) -> np.ndarray:
    device = resolve_torch_device(args.device)
    model = model.to(device)
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), args.project_batch_size):
            batch_texts = [text[:args.max_chars] for text in texts[start:start + args.project_batch_size]]
            if query and args.student_query_prefix:
                batch_texts = [f'{args.student_query_prefix}{text}' for text in batch_texts]
            encoded = tokenizer(
                batch_texts,
                max_length=args.max_seq_length,
                padding=True,
                truncation=True,
                return_tensors='pt',
            )
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
            predicted = model(input_ids=input_ids, attention_mask=attention_mask)
            chunks.append(predicted.cpu().numpy().astype(np.float32))
    return l2_normalize(np.concatenate(chunks, axis=0))


def representation_metrics(
    *,
    tensors: PostingTensors,
    student_doc_dense: np.ndarray,
    student_query_dense: np.ndarray,
    teacher_doc_dense: np.ndarray,
    teacher_query_dense: np.ndarray,
    targets: Any,
    args: argparse.Namespace,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    doc_indices = sample_indices(len(tensors.doc_coord), args.eval_rows, rng)
    query_indices = sample_indices(len(tensors.query_coord), args.eval_rows, rng)
    return {
        'doc_active_jaccard': active_jaccard(
            tensors.doc_coord[doc_indices],
            targets.doc_rot[doc_indices],
            args.active_dims,
        ),
        'doc_coord_cosine': row_cosine(
            tensors.doc_coord[doc_indices],
            targets.doc_rot[doc_indices],
        ),
        'doc_dense_cosine': row_cosine(
            student_doc_dense[doc_indices],
            teacher_doc_dense[doc_indices],
        ),
        'doc_dense_mse': mse(
            student_doc_dense[doc_indices],
            teacher_doc_dense[doc_indices],
        ),
        'doc_sketch_cosine': row_cosine(
            tensors.doc_sketch[doc_indices],
            targets.doc_sketch[doc_indices],
        ),
        'query_active_jaccard': active_jaccard(
            tensors.query_coord[query_indices],
            targets.query_rot[query_indices],
            args.active_dims,
        ),
        'query_coord_cosine': row_cosine(
            tensors.query_coord[query_indices],
            targets.query_rot[query_indices],
        ),
        'query_dense_cosine': row_cosine(
            student_query_dense[query_indices],
            teacher_query_dense[query_indices],
        ),
        'query_dense_mse': mse(
            student_query_dense[query_indices],
            teacher_query_dense[query_indices],
        ),
        'query_sketch_cosine': row_cosine(
            tensors.query_sketch[query_indices],
            targets.query_sketch[query_indices],
        ),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M412 Trainable Student Dense Distillation',
        '',
        'M412 fine-tunes a compact text encoder toward materialized dense',
        'teacher vectors.  Qrels are evaluation-only.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Student model: `{payload['config']['student_model']}`",
        f"- Max train rows: `{payload['config']['max_train_rows']}`",
        f"- Epochs: `{payload['config']['epochs']}`",
        f"- Train last layers: `{payload['config']['train_last_layers']}`",
        '',
        '## Macro Mean',
        '',
        '| Source | NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['main_score']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {float(row['main_score']):.5f} | "
            f"{int(row['tasks'])} |",
        )
    lines.extend([
        '',
        '## Representation Diagnostics',
        '',
        '| Task | Doc Dense Cos | Query Dense Cos | Doc Active Jaccard | Query Active Jaccard |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']['trainable_student_dense']['representation']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_dense_cosine']):.5f} | "
            f"{float(row['query_dense_cosine']):.5f} | "
            f"{float(row['doc_active_jaccard']):.5f} | "
            f"{float(row['query_active_jaccard']):.5f} |",
        )
    lines.extend([
        '',
        '## Unit Rows',
        '',
        '| Task | Source | NDCG@10 | Touch | Dense O@100 | Recall@100 | MRR@20 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        fanout = row.get('fanout', {})
        overlap = row.get('teacher_overlap', {})
        metrics = row.get('metrics', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{float(row['main_score']):.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(overlap.get('overlap_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
            f"{float(metrics.get('map_at_100', 0.0)):.5f} |",
        )
    lines.extend(['', '## Diagnostics', ''])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        lines.append(f"`{unit['diagnostics']}`")
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    task_roots = resolve_task_roots(parse_csv(args.tasks), shared_root=args.shared_root)
    units = [run_task(task_root, args=args) for _name, task_root in task_roots]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get('teacher_overlap', {})
                    break
    payload = {
        'config': {
            'device': args.device,
            'epochs': args.epochs,
            'checkpoint_every_epochs': args.checkpoint_every_epochs,
            'head_hidden_dims': args.head_hidden_dims,
            'max_train_rows': args.max_train_rows,
            'shared_root': str(args.shared_root),
            'student_model': args.student_model,
            'student_query_prefix': args.student_query_prefix,
            'tasks': [name for name, _root in task_roots],
            'train_last_layers': args.train_last_layers,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
