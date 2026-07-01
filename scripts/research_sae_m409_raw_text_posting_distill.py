#!/usr/bin/env python3
"""M409 raw-text to dense-derived posting distillation.

M409 starts Stage B.  Training uses raw text only as input and M408's
dense-derived posting representation as the target.  Qrels are evaluation-only.
"""

from __future__ import annotations

import argparse
import re
import time
import zlib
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
    hard_topk_values,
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


TOKEN_RE = re.compile(r'[a-z0-9]+')
DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m409-raw-text-posting-distill')
DEFAULT_TASKS = 'FiQA2018'


@dataclass(frozen=True)
class TextRow:
    text: str
    target: np.ndarray
    kind: int


class TextPostingDataset(Dataset[TextRow]):
    def __init__(self, rows: Sequence[TextRow]):
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> TextRow:
        return self.rows[index]


class RawTextPostingEncoder(nn.Module):
    def __init__(
        self,
        *,
        buckets: int,
        hidden_dims: int,
        output_dims: int,
        projection: np.ndarray,
        dropout: float,
    ):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            buckets,
            hidden_dims,
            mode='mean',
            include_last_offset=True,
        )
        self.norm = nn.LayerNorm(hidden_dims)
        self.dropout = nn.Dropout(dropout)
        self.coord_head = nn.Linear(hidden_dims, output_dims)
        self.register_buffer(
            'projection',
            torch.tensor(projection, dtype=torch.float32),
        )

    def project_coord(
        self,
        token_ids: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.embedding(token_ids, offsets)
        hidden = self.dropout(self.norm(hidden))
        return self.coord_head(hidden)

    def project_docs(
        self,
        token_ids: torch.Tensor,
        offsets: torch.Tensor,
        *,
        active_dims: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coord = self.project_coord(token_ids, offsets)
        active = hard_topk_values(coord, active_dims)
        sketch = (coord - active) @ self.projection
        return coord, sketch

    def project_queries(
        self,
        token_ids: torch.Tensor,
        offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coord = self.project_coord(token_ids, offsets)
        sketch = coord @ self.projection
        return coord, sketch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M409 raw-text posting distillation canary.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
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
    parser.add_argument('--max-train-rows', type=int, default=32768)
    parser.add_argument('--eval-rows', type=int, default=4096)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--project-batch-size', type=int, default=512)
    parser.add_argument('--buckets', type=int, default=32768)
    parser.add_argument('--hidden-dims', type=int, default=256)
    parser.add_argument('--max-features', type=int, default=192)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--active-weight', type=float, default=2.0)
    parser.add_argument('--inactive-weight', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=409)
    parser.add_argument('--report-name', default='m409_raw_text_posting.md')
    parser.add_argument('--json-name', default='m409_raw_text_posting.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m409] {message}', flush=True)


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
    log(f'{task}: train raw-text encoder')
    model, training = train_text_encoder(
        doc_texts=documents.texts,
        query_texts=queries.texts,
        targets=targets,
        args=args,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    log(f'{task}: project raw-text encoder')
    tensors = project_texts(
        model=model,
        doc_texts=documents.texts,
        query_texts=queries.texts,
        args=args,
    )
    diagnostics = {
        'raw_text_fit': {
            'representation': representation_metrics(
                tensors=tensors,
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
            name='m409_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
        make_route(
            name='m409_raw_text_fit',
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


def train_text_encoder(
    *,
    doc_texts: Sequence[str],
    query_texts: Sequence[str],
    targets: Any,
    args: argparse.Namespace,
    seed: int,
) -> tuple[RawTextPostingEncoder, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = build_training_rows(
        doc_texts=doc_texts,
        query_texts=query_texts,
        doc_targets=targets.doc_rot,
        query_targets=targets.query_rot,
        max_rows=args.max_train_rows,
        rng=rng,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RawTextPostingEncoder(
        buckets=args.buckets,
        hidden_dims=args.hidden_dims,
        output_dims=targets.doc_rot.shape[1],
        projection=targets.projection,
        dropout=args.dropout,
    ).to(device)
    loader = DataLoader(
        TextPostingDataset(rows),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_rows(batch, args=args),
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    traces: dict[str, list[float]] = {
        'active': [],
        'coord': [],
        'inactive': [],
        'loss': [],
    }
    model.train()
    for _epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for token_ids, offsets, coord_targets, kinds in loader:
            token_ids = token_ids.to(device)
            offsets = offsets.to(device)
            coord_targets = coord_targets.to(device)
            kinds = kinds.to(device)
            predicted = model.project_coord(token_ids, offsets)
            coord_loss = F.mse_loss(predicted, coord_targets)
            active_loss, inactive_loss = support_losses(
                predicted=predicted,
                targets=coord_targets,
                kinds=kinds,
                active_dims=args.active_dims,
            )
            loss = (
                coord_loss
                + args.active_weight * active_loss
                + args.inactive_weight * inactive_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_values['active'].append(float(active_loss.detach().cpu()))
            epoch_values['coord'].append(float(coord_loss.detach().cpu()))
            epoch_values['inactive'].append(float(inactive_loss.detach().cpu()))
            epoch_values['loss'].append(float(loss.detach().cpu()))
        for key, values_for_key in epoch_values.items():
            traces[key].append(round(float(np.mean(values_for_key)), 8))
    return model.cpu(), {
        'buckets': args.buckets,
        'device': str(device),
        'epochs': args.epochs,
        'hidden_dims': args.hidden_dims,
        'max_features': args.max_features,
        'rows': len(rows),
        'variant': 'raw_text_fit',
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
) -> list[TextRow]:
    if max_rows <= 0:
        doc_indices = np.arange(len(doc_texts), dtype=np.int64)
        query_indices = np.arange(len(query_texts), dtype=np.int64)
    else:
        query_count = min(len(query_texts), max_rows)
        doc_count = min(len(doc_texts), max_rows - query_count)
        query_indices = rng.choice(len(query_texts), size=query_count, replace=False)
        doc_indices = rng.choice(len(doc_texts), size=doc_count, replace=False)
    rows = [
        TextRow(doc_texts[int(index)], doc_targets[int(index)], 0)
        for index in doc_indices.tolist()
    ]
    rows.extend(
        TextRow(query_texts[int(index)], query_targets[int(index)], 1)
        for index in query_indices.tolist()
    )
    return rows


def support_losses(
    *,
    predicted: torch.Tensor,
    targets: torch.Tensor,
    kinds: torch.Tensor,
    active_dims: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del kinds
    target_active = hard_topk_values(targets, active_dims)
    mask = (target_active.abs() > 0.0).to(predicted.dtype)
    active_loss = F.mse_loss(predicted * mask, target_active)
    inactive_loss = F.mse_loss(predicted * (1.0 - mask), targets * (1.0 - mask))
    return active_loss, inactive_loss


def collate_rows(
    rows: Sequence[TextRow],
    *,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    token_chunks = []
    offsets = [0]
    targets = []
    kinds = []
    for row in rows:
        ids = tokenize_to_buckets(
            row.text,
            buckets=args.buckets,
            max_features=args.max_features,
        )
        token_chunks.extend(ids)
        offsets.append(len(token_chunks))
        targets.append(row.target)
        kinds.append(row.kind)
    if not token_chunks:
        token_chunks = [0]
        offsets = [0, 1] * len(rows)
    return (
        torch.tensor(token_chunks, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(np.asarray(targets, dtype=np.float32), dtype=torch.float32),
        torch.tensor(kinds, dtype=torch.long),
    )


def tokenize_to_buckets(
    text: str,
    *,
    buckets: int,
    max_features: int,
) -> list[int]:
    tokens = TOKEN_RE.findall(text.lower())
    features: list[str] = []
    features.extend(f'w:{token}' for token in tokens)
    features.extend(
        f'b:{left}_{right}'
        for left, right in zip(tokens, tokens[1:], strict=False)
    )
    for token in tokens:
        if len(token) <= 3:
            features.append(f'c:{token}')
        else:
            features.extend(f'c:{token[i:i + 3]}' for i in range(len(token) - 2))
    if not features:
        features = ['<empty>']
    if len(features) > max_features:
        features = features[:max_features]
    return [stable_bucket(feature, buckets) for feature in features]


def stable_bucket(value: str, buckets: int) -> int:
    return int(zlib.crc32(value.encode('utf-8')) % buckets)


def project_texts(
    *,
    model: RawTextPostingEncoder,
    doc_texts: Sequence[str],
    query_texts: Sequence[str],
    args: argparse.Namespace,
) -> PostingTensors:
    model.eval()
    doc_coord_chunks = []
    doc_sketch_chunks = []
    query_coord_chunks = []
    query_sketch_chunks = []
    with torch.no_grad():
        for batch_texts in text_batches(doc_texts, args.project_batch_size):
            token_ids, offsets = collate_texts(batch_texts, args=args)
            coord, sketch = model.project_docs(token_ids, offsets, active_dims=args.active_dims)
            doc_coord_chunks.append(coord.cpu().numpy().astype(np.float32))
            doc_sketch_chunks.append(sketch.cpu().numpy().astype(np.float32))
        for batch_texts in text_batches(query_texts, args.project_batch_size):
            token_ids, offsets = collate_texts(batch_texts, args=args)
            coord, sketch = model.project_queries(token_ids, offsets)
            query_coord_chunks.append(coord.cpu().numpy().astype(np.float32))
            query_sketch_chunks.append(sketch.cpu().numpy().astype(np.float32))
    return PostingTensors(
        doc_coord=np.concatenate(doc_coord_chunks, axis=0),
        query_coord=np.concatenate(query_coord_chunks, axis=0),
        doc_sketch=np.concatenate(doc_sketch_chunks, axis=0),
        query_sketch=np.concatenate(query_sketch_chunks, axis=0),
    )


def text_batches(texts: Sequence[str], batch_size: int) -> Sequence[Sequence[str]]:
    for start in range(0, len(texts), batch_size):
        yield texts[start:start + batch_size]


def collate_texts(
    texts: Sequence[str],
    *,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    token_chunks = []
    offsets = [0]
    for text in texts:
        ids = tokenize_to_buckets(
            text,
            buckets=args.buckets,
            max_features=args.max_features,
        )
        token_chunks.extend(ids)
        offsets.append(len(token_chunks))
    if not token_chunks:
        token_chunks = [0]
        offsets = [0, 1] * len(texts)
    return (
        torch.tensor(token_chunks, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
    )


def representation_metrics(
    *,
    tensors: PostingTensors,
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
        'doc_coord_mse': mse(
            tensors.doc_coord[doc_indices],
            targets.doc_rot[doc_indices],
        ),
        'doc_sketch_cosine': row_cosine(
            tensors.doc_sketch[doc_indices],
            targets.doc_sketch[doc_indices],
        ),
        'doc_sketch_mse': mse(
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
        'query_coord_mse': mse(
            tensors.query_coord[query_indices],
            targets.query_rot[query_indices],
        ),
        'query_sketch_cosine': row_cosine(
            tensors.query_sketch[query_indices],
            targets.query_sketch[query_indices],
        ),
        'query_sketch_mse': mse(
            tensors.query_sketch[query_indices],
            targets.query_sketch[query_indices],
        ),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M409 Raw Text Posting Distillation',
        '',
        'M409 trains raw text directly to M408 dense-derived posting targets.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Active dims: `{payload['config']['active_dims']}`",
        f"- Sketch dims: `{payload['config']['sketch_dims']}`",
        f"- Max train rows: `{payload['config']['max_train_rows']}`",
        f"- Epochs: `{payload['config']['epochs']}`",
        f"- Buckets: `{payload['config']['buckets']}`",
        f"- Hidden dims: `{payload['config']['hidden_dims']}`",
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
        '| Task | Variant | Doc Cos | Doc Jaccard | Doc Sketch Cos | Query Cos | Query Jaccard | Query Sketch Cos |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for variant, diagnostics in sorted(unit['diagnostics'].items()):
            row = diagnostics['representation']
            lines.append(
                f"| `{unit['task']}` | `{variant}` | "
                f"{float(row['doc_coord_cosine']):.5f} | "
                f"{float(row['doc_active_jaccard']):.5f} | "
                f"{float(row['doc_sketch_cosine']):.5f} | "
                f"{float(row['query_coord_cosine']):.5f} | "
                f"{float(row['query_active_jaccard']):.5f} | "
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
    lines.extend(['', '## Training', ''])
    for unit in payload['units']:
        lines.append(f"### `{unit['task']}`")
        for variant, diagnostics in sorted(unit['diagnostics'].items()):
            lines.append(f"- `{variant}`: `{diagnostics['training']}`")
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
            'buckets': args.buckets,
            'epochs': args.epochs,
            'hidden_dims': args.hidden_dims,
            'max_train_rows': args.max_train_rows,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'tasks': [name for name, _root in task_roots],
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
