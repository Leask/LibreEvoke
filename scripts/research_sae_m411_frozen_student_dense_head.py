#!/usr/bin/env python3
"""M411 frozen student dense-head distillation.

M411 starts the real raw-text student route:

    raw text -> frozen student encoder -> learned dense head -> M408 posting

The loss uses only materialized dense vectors as teacher targets.  Qrels are
evaluation-only and are not used by the student training step.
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
from torch.utils.data import DataLoader, TensorDataset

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


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m411-frozen-student-dense-head')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_STUDENT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


@dataclass(frozen=True)
class EncodeResult:
    matrix: np.ndarray
    seconds: float


class DenseHead(nn.Module):
    def __init__(
        self,
        *,
        hidden_dims: Sequence[int],
        input_dims: int,
        output_dims: int,
        dropout: float,
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.LayerNorm(input_dims),
            nn.Dropout(dropout),
        ]
        previous_dims = input_dims
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(previous_dims, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
            ])
            previous_dims = hidden_dim
        layers.append(nn.Linear(previous_dims, output_dims))
        self.layers = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M411 frozen student dense-head canary.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--student-model', default=DEFAULT_STUDENT_MODEL)
    parser.add_argument('--student-query-prefix', default='')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--encoder-device', default='cuda')
    parser.add_argument('--train-device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--train-batch-size', type=int, default=1024)
    parser.add_argument('--max-seq-length', type=int, default=512)
    parser.add_argument('--max-chars', type=int, default=12000)
    parser.add_argument('--encode-log-every', type=int, default=4096)
    parser.add_argument('--max-train-rows', type=int, default=32768)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--head-hidden-dims', default='')
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--cosine-weight', type=float, default=1.0)
    parser.add_argument('--mse-weight', type=float, default=1.0)
    parser.add_argument('--raw-mse-weight', type=float, default=0.05)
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
    parser.add_argument('--seed', type=int, default=411)
    parser.add_argument('--report-name', default='m411_frozen_student_dense_head.md')
    parser.add_argument('--json-name', default='m411_frozen_student_dense_head.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m411] {message}', flush=True)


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
    encoder = load_student_encoder(args)
    log(f'{task}: encode student documents')
    doc_features = encode_texts(
        documents.texts,
        encoder=encoder,
        args=args,
        query=False,
        label='student documents',
    )
    log(f'{task}: encode student queries')
    query_features = encode_texts(
        queries.texts,
        encoder=encoder,
        args=args,
        query=True,
        label='student queries',
    )
    log(f'{task}: train dense head')
    model, training = train_dense_head(
        doc_features=doc_features.matrix,
        query_features=query_features.matrix,
        doc_targets=documents.matrix,
        query_targets=queries.matrix,
        args=args,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    log(f'{task}: project student dense')
    student_doc_dense = project_dense_head(
        model=model,
        features=doc_features.matrix,
        args=args,
    )
    student_query_dense = project_dense_head(
        model=model,
        features=query_features.matrix,
        args=args,
    )
    tensors = postprocess_encoded(
        doc_matrix=student_doc_dense,
        query_matrix=student_query_dense,
        targets=targets,
        args=args,
    )
    diagnostics = {
        'frozen_student_dense_head': {
            'encoding_seconds': {
                'documents': round(doc_features.seconds, 3),
                'queries': round(query_features.seconds, 3),
            },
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
            name='m411_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
        make_route(
            name='m411_student_structural_tail',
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


def load_student_encoder(args: argparse.Namespace) -> Any:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        args.student_model,
        device=args.encoder_device,
        trust_remote_code=args.trust_remote_code,
    )
    if hasattr(model, 'max_seq_length'):
        current = int(getattr(model, 'max_seq_length') or args.max_seq_length)
        model.max_seq_length = min(current, args.max_seq_length)
    return model


def encode_texts(
    texts: Sequence[str],
    *,
    encoder: Any,
    args: argparse.Namespace,
    query: bool,
    label: str,
) -> EncodeResult:
    started = time.perf_counter()
    chunks = []
    next_log = args.encode_log_every
    for start in range(0, len(texts), args.batch_size):
        clipped = [text[:args.max_chars] for text in texts[start:start + args.batch_size]]
        if query and args.student_query_prefix:
            values = [f'{args.student_query_prefix}{text}' for text in clipped]
        else:
            values = clipped
        vectors = encoder.encode(
            values,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        chunks.append(np.asarray(vectors, dtype=np.float32))
        done = min(start + args.batch_size, len(texts))
        if args.encode_log_every > 0 and done >= next_log:
            log(f'encoded {label}: {done}/{len(texts)}')
            next_log += args.encode_log_every
    if chunks:
        matrix = np.concatenate(chunks, axis=0)
    else:
        matrix = np.empty((0, 0), dtype=np.float32)
    return EncodeResult(matrix=l2_normalize(matrix), seconds=time.perf_counter() - started)


def train_dense_head(
    *,
    doc_features: np.ndarray,
    query_features: np.ndarray,
    doc_targets: np.ndarray,
    query_targets: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> tuple[DenseHead, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    features, targets = build_training_rows(
        doc_features=doc_features,
        query_features=query_features,
        doc_targets=doc_targets,
        query_targets=query_targets,
        max_rows=args.max_train_rows,
        rng=rng,
    )
    device = resolve_torch_device(args.train_device)
    model = DenseHead(
        hidden_dims=parse_int_csv(args.head_hidden_dims),
        input_dims=features.shape[1],
        output_dims=targets.shape[1],
        dropout=args.dropout,
    ).to(device)
    dataset = TensorDataset(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(l2_normalize(targets), dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    traces: dict[str, list[float]] = {
        'cosine': [],
        'loss': [],
        'mse': [],
        'raw_mse': [],
    }
    model.train()
    for _epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            predicted = model(batch_features)
            predicted_norm = F.normalize(predicted, p=2.0, dim=1, eps=1.0e-12)
            cosine_loss = 1.0 - torch.sum(
                predicted_norm * batch_targets,
                dim=1,
            ).mean()
            mse_loss = F.mse_loss(predicted_norm, batch_targets)
            raw_mse_loss = F.mse_loss(predicted, batch_targets)
            loss = (
                args.cosine_weight * cosine_loss
                + args.mse_weight * mse_loss
                + args.raw_mse_weight * raw_mse_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_values['cosine'].append(float(cosine_loss.detach().cpu()))
            epoch_values['loss'].append(float(loss.detach().cpu()))
            epoch_values['mse'].append(float(mse_loss.detach().cpu()))
            epoch_values['raw_mse'].append(float(raw_mse_loss.detach().cpu()))
        for key, values_for_key in epoch_values.items():
            traces[key].append(round(float(np.mean(values_for_key)), 8))
    return model.cpu(), {
        'device': str(device),
        'epochs': args.epochs,
        'feature_dims': int(features.shape[1]),
        'head_hidden_dims': parse_int_csv(args.head_hidden_dims),
        'max_train_rows': args.max_train_rows,
        'output_dims': int(targets.shape[1]),
        'rows': int(len(features)),
        'variant': 'frozen_student_dense_head',
        **{f'{key}_trace': values for key, values in traces.items()},
    }


def build_training_rows(
    *,
    doc_features: np.ndarray,
    query_features: np.ndarray,
    doc_targets: np.ndarray,
    query_targets: np.ndarray,
    max_rows: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if max_rows <= 0:
        doc_indices = np.arange(len(doc_features), dtype=np.int64)
        query_indices = np.arange(len(query_features), dtype=np.int64)
    else:
        query_count = min(len(query_features), max_rows)
        doc_count = min(len(doc_features), max_rows - query_count)
        query_indices = rng.choice(len(query_features), size=query_count, replace=False)
        doc_indices = rng.choice(len(doc_features), size=doc_count, replace=False)
    features = np.concatenate(
        [doc_features[doc_indices], query_features[query_indices]],
        axis=0,
    ).astype(np.float32)
    targets = np.concatenate(
        [doc_targets[doc_indices], query_targets[query_indices]],
        axis=0,
    ).astype(np.float32)
    return features, targets


def resolve_torch_device(name: str) -> torch.device:
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def parse_int_csv(value: str) -> list[int]:
    if not value.strip():
        return []
    return [int(part.strip()) for part in value.split(',') if part.strip()]


def project_dense_head(
    *,
    model: DenseHead,
    features: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    device = resolve_torch_device(args.train_device)
    model = model.to(device)
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(features), args.train_batch_size):
            batch = torch.tensor(
                features[start:start + args.train_batch_size],
                dtype=torch.float32,
                device=device,
            )
            predicted = model(batch)
            predicted = F.normalize(predicted, p=2.0, dim=1, eps=1.0e-12)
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
        '# M411 Frozen Student Dense-Head Distillation',
        '',
        'M411 trains a lightweight dense head on top of a frozen raw-text',
        'student encoder.  The loss uses only materialized dense teacher',
        'vectors; qrels are evaluation-only.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Student model: `{payload['config']['student_model']}`",
        f"- Encoder device: `{payload['config']['encoder_device']}`",
        f"- Train device: `{payload['config']['train_device']}`",
        f"- Max train rows: `{payload['config']['max_train_rows']}`",
        f"- Epochs: `{payload['config']['epochs']}`",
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
        (
            '| Task | Variant | Doc Dense Cos | Query Dense Cos | '
            'Doc Active Jaccard | Query Active Jaccard | Doc Sketch Cos | '
            'Query Sketch Cos |'
        ),
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for variant, diagnostics in sorted(unit['diagnostics'].items()):
            row = diagnostics['representation']
            lines.append(
                f"| `{unit['task']}` | `{variant}` | "
                f"{float(row['doc_dense_cosine']):.5f} | "
                f"{float(row['query_dense_cosine']):.5f} | "
                f"{float(row['doc_active_jaccard']):.5f} | "
                f"{float(row['query_active_jaccard']):.5f} | "
                f"{float(row['doc_sketch_cosine']):.5f} | "
                f"{float(row['query_sketch_cosine']):.5f} |",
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
            'active_dims': args.active_dims,
            'batch_size': args.batch_size,
            'encoder_device': args.encoder_device,
            'epochs': args.epochs,
            'head_hidden_dims': args.head_hidden_dims,
            'max_train_rows': args.max_train_rows,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'student_model': args.student_model,
            'student_query_prefix': args.student_query_prefix,
            'tasks': [name for name, _root in task_roots],
            'train_device': args.train_device,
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
